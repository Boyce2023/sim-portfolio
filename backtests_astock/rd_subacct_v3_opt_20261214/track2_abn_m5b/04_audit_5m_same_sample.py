#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""04_audit_5m_same_sample.py — Strict same-sample (has_5m==True) 5m exit audit on all_strategies_5m_complete_pit.parquet."""
from __future__ import annotations

import os, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import _v3_common as vc  # noqa: E402
import _v3_sim as vs  # noqa: E402
import _v3_loader as vl  # noqa: E402
import _common_26h2 as c26  # noqa: E402


def run_5m_compare(pool: pd.DataFrame, stk_map: dict, rst_map: dict, bars_5m: dict, ctx: dict, base_cfg: dict[str, Any], label: str) -> list[dict[str, Any]]:
    bms = {"60": ctx["idx_maps"]["sh000002"], "00": ctx["idx_maps"]["sz399107"], "30": ctx["idx_maps"]["sz399102"], "68": ctx["idx_maps"]["sh000688"]}
    same_rows: dict[str, list[float]] = {"daily": [], "5m_1030_vwap": [], "5m_1345_fade": []}
    n_tot = len(pool)
    for r in pool.to_dict("records"):
        c6 = str(r["code6"]).zfill(6)
        bd = str(r["date"])[:10]
        stk = stk_map.get(c6)
        if stk is None or bd not in stk["d2i"]:
            continue
        b0 = stk["d2i"][bd]
        t10, t30 = rst_map.get(c6, ([], []))
        idx_m = bms.get(c6[:2], bms["00"])
        c_1030 = dict(base_cfg, mode_5m="1030_vwap")
        c_1345 = dict(base_cfg, mode_5m="1345_fade")
        has5, r_1030 = vs.sim_exit_5m(stk, bars_5m, b0, c6, idx_m, t10, t30, c_1030, fee_rt=0.0080)
        if not has5:
            continue
        _, r_1345 = vs.sim_exit_5m(stk, bars_5m, b0, c6, idx_m, t10, t30, c_1345, fee_rt=0.0080)
        r_d = vs.sim_exit_daily(stk, b0, c6, idx_m, t10, t30, base_cfg, fee_rt=0.0080)
        if r_d.get("ok") and r_1030.get("ok") and r_1345.get("ok"):
            same_rows["daily"].append(float(r_d["net_ret_080"]))
            same_rows["5m_1030_vwap"].append(float(r_1030["net_ret_080"]))
            same_rows["5m_1345_fade"].append(float(r_1345["net_ret_080"]))

    n5 = len(same_rows["daily"])
    cov = round(100.0 * n5 / max(n_tot, 1), 1)
    out = []
    for mnm, arr in same_rows.items():
        a = np.asarray(arr, dtype=float)
        out.append({
            "pool": label, "n_total": n_tot, "n_has_5m": n5, "cov_pct": cov,
            "mode": mnm,
            "wr_pct": round(float((a > 0).mean() * 100.0), 1) if n5 else None,
            "avg80_pct": round(float(a.mean() * 100.0), 2) if n5 else None,
            "diff_vs_daily_pp": round(float((a.mean() - np.mean(same_rows["daily"])) * 100.0), 2) if n5 else None,
        })
    return out


def main() -> None:
    t0 = time.time()
    ctx = c26.load_market_context()
    s4_raw = pd.read_parquet(vc.CACHE_DIR / "s4_mother_pool.parquet")
    c3_raw = pd.read_parquet(vc.CACHE_DIR / "c3_mother_pool.parquet")
    m_raw = pd.read_parquet(vc.CACHE_DIR / "m5b_mother_pool.parquet")

    s4_m = (~s4_raw["zdjk_ext"]) & s4_raw["t1_ds_zt"].between(1, 2) & (s4_raw["t1_amt_yi"] >= 8.0) & (s4_raw["t1_real_turn"] > 35.0) & (s4_raw["t1_reg_risk_10d"].fillna(0) > 0) & s4_raw["t1_min_abn_space"].between(0.01, 12.0) & s4_raw["open_ret"].between(-0.035 - 1e-9, 0.035 + 1e-9)
    c3_14m = (~c3_raw["zdjk_ext"]) & c3_raw["a14_pass"].fillna(False) & c3_raw["t1_ds_zt"].between(3, 18) & c3_raw["t1_min_abn_space"].between(0.01, 12.0) & (c3_raw["t1_amt_vs_ma5"] <= 0.90) & c3_raw["open_ret"].between(-0.04, 0.02)
    c3_13m = (~c3_raw["zdjk_ext"]) & c3_raw["t1_ds_zt"].between(3, 18) & c3_raw["t1_min_abn_space"].between(0.01, 12.0) & (c3_raw["t1_amt_vs_ma5"] <= 0.90) & c3_raw["open_ret"].between(-0.04, 0.02)
    is_s4 = m_raw["t1_days_since_zt"].isin([1, 2]) & (m_raw["t1_real_turn"] > 35.0) & m_raw["t1_min_abn_space"].between(0.01, 12.0)
    m5b_m = m_raw["a14_pass"].fillna(False) & (~m_raw["zdjk_ext"]) & (m_raw["t1_amt_20d_max"] >= 20.0) & (~is_s4) & m_raw["t1_days_since_anchor_50m"].between(1, 25) & m_raw["t1_min_abn_space"].between(0.01, 15.0) & (m_raw["t1_vol_ratio_5d"] >= 1.20) & m_raw["t0_open_ret"].between(-0.03, 0.03)

    all_codes = set(s4_raw.loc[s4_m, "code6"]) | set(c3_raw.loc[c3_13m, "code6"]) | set(m_raw.loc[m5b_m, "code6"])
    stk_map, rst_map = vl.load_stk_and_rst(ctx, all_codes)
    bars_5m = vl.load_5m_bars_for_codes(all_codes)

    rows = []
    rows.extend(run_5m_compare(s4_raw[s4_m], stk_map, rst_map, bars_5m, ctx, {"hold_cap": 1, "zt_ride": True, "abn93": True, "d0_zt_only": True}, "S4_Pure"))
    rows.extend(run_5m_compare(c3_raw[c3_14m], stk_map, rst_map, bars_5m, ctx, {"hold_cap": 3, "zt_ride": True, "abn93": True}, "C3_A14"))
    rows.extend(run_5m_compare(c3_raw[c3_13m], stk_map, rst_map, bars_5m, ctx, {"hold_cap": 3, "zt_ride": True, "abn93": True}, "C3_A13_All"))
    rows.extend(run_5m_compare(m_raw[m5b_m], stk_map, rst_map, bars_5m, ctx, {"hold_cap": 1, "zt_ride": True, "abn93": True, "d0_zt_only": True}, "M5b_A14"))
    df = pd.DataFrame(rows)
    df.to_csv(vc.CACHE_DIR / "audit_5m_same_sample.csv", index=False)
    print(f"[04_audit_5m DONE in {time.time()-t0:.1f}s]")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
