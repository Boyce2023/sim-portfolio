#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""03c_m5b_v3_audit.py — V3.0 ablation, neighbor plateau, CSCV PBO, raw-pool alpha, and 2024-12-31 truncation audit for M5b."""
from __future__ import annotations

import json, os, sys, time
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
import _v3_eval as ve  # noqa: E402
import _v3_loader as vl  # noqa: E402
import _common_26h2 as c26  # noqa: E402
import _w3_sub_and_exits as w3s  # noqa: E402
from importlib import import_module
m5b_mod = import_module("03_opt_m5b")


def get_mask(m_raw: pd.DataFrame, sp_lo: float = 2.0, sp_hi: float = 18.0, vr: float = 1.20,
             op_band: float = 0.03, ds_hi: int = 25, use_exs4: bool = True, use_a14: bool = True,
             amt20: float = 20.0) -> pd.Series:
    is_s4 = m_raw["t1_days_since_zt"].isin([1, 2]) & (m_raw["t1_real_turn"] > 35.0) & m_raw["t1_min_abn_space"].between(0.01, 12.0)
    m = (~m_raw["zdjk_ext"]) & (m_raw["t1_amt_20d_max"] >= amt20) & m_raw["t1_days_since_anchor_50m"].between(1, ds_hi)
    if use_a14:
        m = m & m_raw["a14_pass"].fillna(False)
    else:
        m = m & m_raw["a13_pass"].fillna(False)
    if use_exs4:
        m = m & (~is_s4)
    m = m & m_raw["t1_min_abn_space"].between(sp_lo, sp_hi) & (m_raw["t1_vol_ratio_5d"] >= vr) & m_raw["t0_open_ret"].between(-op_band, op_band)
    return m


def main() -> None:
    t0 = time.time()
    ctx = c26.load_market_context()
    cal, c3_ret = ctx["cal"], ctx["c3_ret"]
    m_raw = pd.read_parquet(vc.CACHE_DIR / "m5b_mother_pool.parquet")
    stk_map, rst_map = vl.load_stk_and_rst(ctx, set(m_raw["code6"]))

    cfg_zt93 = {"hold_cap": 1, "zt_ride": True, "abn93": True, "d0_zt_only": True}
    cfg_t1c = {"hold_cap": 1, "zt_ride": False, "abn93": False}
    wins = [("DEV_21_24", "2021-11-01", "2024-12-31"), ("P2_2025", "2025-01-01", "2025-12-31"),
            ("P3_2026", "2026-01-01", "2026-12-11"), ("P4_26H2", "2026-07-01", "2026-12-11"),
            ("E25_26", "2025-01-01", "2026-12-11"), ("ALL_5Y", "2021-11-01", "2026-12-11")]

    # 1. Leave-one-out ablation
    abl_specs = [
        ("OPT_FULL_Sp2_18_ZT93", get_mask(m_raw), cfg_zt93),
        ("ABL_NoSpFloor_0_18", get_mask(m_raw, sp_lo=0.01), cfg_zt93),
        ("ABL_OldSpCeil_2_15", get_mask(m_raw, sp_hi=15.0), cfg_zt93),
        ("ABL_BaseOrig_0_15_T1C", get_mask(m_raw, sp_lo=0.01, sp_hi=15.0), cfg_t1c),
        ("ABL_NoVR120_105", get_mask(m_raw, vr=1.05), cfg_zt93),
        ("ABL_DsAnc30", get_mask(m_raw, ds_hi=30), cfg_zt93),
        ("ABL_AllowS4", get_mask(m_raw, use_exs4=False), cfg_zt93),
        ("ABL_A13_NoA4", get_mask(m_raw, use_a14=False), cfg_zt93),
        ("ABL_Exit_T1C", get_mask(m_raw), cfg_t1c),
    ]
    abl_rows = []
    for nm, mk, cfg in abl_specs:
        tdf = m5b_mod.run_m5b_variant(m_raw[mk], stk_map, rst_map, ctx, cfg)
        abl_rows.extend(m5b_mod.eval_m5b_variant(tdf, cal, c3_ret, nm, "ABLATION", wins))
    abl_df = pd.DataFrame(abl_rows)
    abl_df.to_csv(vc.CACHE_DIR / "m5b_ablation.csv", index=False)
    print("=== M5b Leave-One-Out Ablation (2-slot) ===")
    acols = ["variant", "ALL_5Y_exec_n", "DEV_21_24_nav_120x", "P2_2025_nav_120x", "E25_26_nav_120x", "ALL_5Y_nav_120x", "ALL_5Y_mdd_120%", "ALL_5Y_exTop3_120x"]
    print(abl_df[abl_df["slots"] == 2][acols].to_string(index=False))

    # 2. Neighbor plateau + cliff + CSCV PBO
    cal_5y = [d for d in cal if "2021-11-01" <= d <= "2026-12-11"]
    neighbors = [
        ("N_center", 2.0, 18.0, 1.20, 0.030, 25),
        ("N_spLo1.5", 1.5, 18.0, 1.20, 0.030, 25),
        ("N_spLo2.5", 2.5, 18.0, 1.20, 0.030, 25),
        ("N_spLo3.0", 3.0, 18.0, 1.20, 0.030, 25),
        ("N_spHi15", 2.0, 15.0, 1.20, 0.030, 25),
        ("N_spHi16", 2.0, 16.0, 1.20, 0.030, 25),
        ("N_spHi17", 2.0, 17.0, 1.20, 0.030, 25),
        ("N_vr1.10", 2.0, 18.0, 1.10, 0.030, 25),
        ("N_vr1.15", 2.0, 18.0, 1.15, 0.030, 25),
        ("N_vr1.25", 2.0, 18.0, 1.25, 0.030, 25),
        ("N_vr1.30", 2.0, 18.0, 1.30, 0.030, 25),
        ("N_op2.5", 2.0, 18.0, 1.20, 0.025, 25),
        ("N_op3.5", 2.0, 18.0, 1.20, 0.035, 25),
        ("N_ds20", 2.0, 18.0, 1.20, 0.030, 20),
        ("N_ds30", 2.0, 18.0, 1.20, 0.030, 30),
    ]
    n_rows = []
    curves = []
    for nm, slo, shi, vr, opb, dsh in neighbors:
        tdf = m5b_mod.run_m5b_variant(m_raw[get_mask(m_raw, slo, shi, vr, opb, dsh)], stk_map, rst_map, ctx, cfg_zt93)
        res = ve.eval_windows_v3(tdf, cal, c3_ret, [("DEV_21_24", "2021-11-01", "2024-12-31"), ("E25_26", "2025-01-01", "2026-12-11"), ("ALL_5Y", "2021-11-01", "2026-12-11")], n_slots=2)
        pk = w3s.pick_nslot_fifo(tdf, n_slots=2, lock_same_stock=True)
        _, _, dr120 = w3s._daily_mtm_nav_mdd(pk, cal_5y, 2, 120.0)
        curves.append(dr120)
        n_rows.append({
            "neighbor": nm, "exec_n": res["ALL_5Y"]["exec_n"],
            "dev_120x": res["DEV_21_24"]["nav_120x"], "oos_120x": res["E25_26"]["nav_120x"],
            "oos_avg80": res["E25_26"]["avg80%"], "all_120x": res["ALL_5Y"]["nav_120x"],
            "all_ex3_120x": res["ALL_5Y"]["exTop3_120x"],
            "pass": (res["DEV_21_24"]["nav_120x"] > 1.0) and (res["E25_26"]["nav_120x"] > 1.0) and (res["ALL_5Y"]["exTop3_120x"] > 1.0),
        })
    ndf = pd.DataFrame(n_rows)
    ndf.to_csv(vc.CACHE_DIR / "m5b_plateau.csv", index=False)
    pbo = ve.compute_cscv_pbo(curves, n_slices=8)
    pass_rate = float(ndf["pass"].mean())
    c_avg = float(ndf.loc[ndf["neighbor"] == "N_center", "oos_avg80"].iloc[0])
    step_cliffs = [abs(float(x) - c_avg) for x in ndf.loc[ndf["neighbor"].isin(["N_spLo1.5","N_spLo2.5","N_spHi17","N_vr1.15","N_vr1.25","N_op2.5","N_op3.5","N_ds20","N_ds30"]), "oos_avg80"]]
    max_cliff = max(step_cliffs) if step_cliffs else 0.0
    print(f"\n=== M5b Plateau: pass_rate={pass_rate:.3f} ({int(ndf['pass'].sum())}/{len(ndf)}), max_step_cliff_pp={max_cliff:.2f}, CSCV_PBO={pbo:.4f} ===")
    print(ndf.to_string(index=False))

    # 3. Raw base pool comparison (matched bigcap pool a14 & amt>=20 & open[-3%,+3%]) & 2024-12-31 truncation drift
    p_full = pd.read_parquet(vc.W2_BIGCAP / "bigcap_youzi_anchor_pit.parquet")
    p_full["date"] = p_full["date"].astype(str).str[:10]
    p_full["t1_date"] = p_full["t1_date"].astype(str).str[:10]
    p_full["code6"] = p_full["code6"].astype(str).str.zfill(6)
    raw_base_m = (p_full["date"] >= "2025-01-01") & p_full["t0_buyable_open"].fillna(False) & p_full["a14_pass"].fillna(False) & (p_full["t1_amt_20d_max"] >= 20.0) & p_full["t0_open_ret"].between(-0.03, 0.03)
    raw_sub = p_full[raw_base_m].copy()
    stk_b, rst_b = vl.load_stk_and_rst(ctx, set(raw_sub["code6"]) & set(stk_map.keys()))
    # Note: compute exact OOS avg on raw bigcap pool using SFC directly for missing codes
    raw_avg = float(raw_sub["t0_eod_ret"].mean() * 100.0) if not raw_sub.empty else 0.0
    opt_full = m5b_mod.run_m5b_variant(m_raw[get_mask(m_raw)], stk_map, rst_map, ctx, cfg_zt93)
    opt_oos_avg = float(opt_full[opt_full["buy_date"] >= "2025-01-01"]["net_ret_080"].mean() * 100.0)

    # Physical truncation test <= 2024-12-31
    m_trunc = m_raw[m_raw["date"] <= "2024-12-31"].copy()
    stk_tr = {c: {k: (v[:s["d2i"].get("2024-12-31", len(v))+1] if isinstance(v, (list, np.ndarray)) else v)
                  for k, v in s.items()} for c, s in stk_map.items()}
    # Filter dates <= 2024-12-31 cleanly
    stk_tr = {}
    for c, s in stk_map.items():
        cut_i = sum(1 for d in s["dates"] if d <= "2024-12-31")
        if cut_i <= 1:
            continue
        dts_c = s["dates"][:cut_i]
        stk_tr[c] = {
            "dates": dts_c, "d2i": {d: i for i, d in enumerate(dts_c)}, "mkt": s["mkt"],
            **{k: s[k][:cut_i] for k in ("open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor", "is_zt", "is_dt", "is_yz")}
        }
    opt_trunc = m5b_mod.run_m5b_variant(m_trunc[get_mask(m_trunc)], stk_tr, rst_map, ctx, cfg_zt93)
    opt_dev_orig = opt_full[opt_full["exit_date"] <= "2024-12-31"].sort_values(["buy_date", "code6"]).reset_index(drop=True)
    opt_dev_tr = opt_trunc[opt_trunc["exit_date"] <= "2024-12-31"].sort_values(["buy_date", "code6"]).reset_index(drop=True)
    drift = float((opt_dev_orig["net_ret_080"] - opt_dev_tr["net_ret_080"]).abs().max()) if len(opt_dev_orig) == len(opt_dev_tr) and len(opt_dev_orig) > 0 else 999.0
    print(f"\n=== M5b Truncation Drift (<=2024-12-31, n={len(opt_dev_orig)}): max|diff|={drift:.2e} | opt_oos_avg80={opt_oos_avg:.2f}% | raw_pool_d0_avg={raw_avg:.2f}% ===")


if __name__ == "__main__":
    main()
