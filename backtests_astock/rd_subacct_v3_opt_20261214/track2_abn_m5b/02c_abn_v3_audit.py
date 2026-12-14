#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""02c_abn_v3_audit.py — Leave-one-out ablation, plateau, PBO, raw-pool alpha, and 2024-12-31 truncation for abn_combo."""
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
import _v3_eval as ve  # noqa: E402
import _v3_loader as vl  # noqa: E402
import _common_26h2 as c26  # noqa: E402
import _w3_sub_and_exits as w3s  # noqa: E402
from importlib import import_module
abn_mod = import_module("02_opt_abn_combo")


def build_combo_df(s4_raw: pd.DataFrame, c3_raw: pd.DataFrame, stk_map: dict, rst_map: dict, ctx: dict,
                   sp_lo: float = 0.01, sp_hi: float = 12.0, s4_op: float = 0.035,
                   c3_vol: float = 0.90, c3_hold: int = 2, c3_zt: bool = True,
                   use_a14_c3: bool = True, use_ge13t: bool = True) -> pd.DataFrame:
    s4_m = (
        (~s4_raw["zdjk_ext"]) & s4_raw["t1_ds_zt"].between(1, 2)
        & (s4_raw["t1_amt_yi"] >= 8.0) & (s4_raw["t1_real_turn"] > 35.0)
        & (s4_raw["t1_reg_risk_10d"].fillna(0) > 0)
        & s4_raw["t1_min_abn_space"].between(sp_lo, sp_hi)
        & s4_raw["open_ret"].between(-s4_op - 1e-9, s4_op + 1e-9)
    )
    c3_m = (
        (~c3_raw["zdjk_ext"])
        & c3_raw["t1_ds_zt"].between(3, 18) & c3_raw["t1_min_abn_space"].between(sp_lo, sp_hi)
        & (c3_raw["t1_amt_vs_ma5"] <= c3_vol) & c3_raw["open_ret"].between(-0.04, 0.02)
    )
    if use_a14_c3:
        c3_m = c3_m & c3_raw["a14_pass"].fillna(False)
    if use_ge13t:
        s4_m = s4_m & (s4_raw["t1_mkt_t"] >= 1.3)
        c3_m = c3_m & (c3_raw["t1_mkt_t"] >= 1.3)

    cfg_s4 = {"hold_cap": 1, "zt_ride": True, "abn93": True, "d0_zt_only": True, "max_zt_hold": 8}
    cfg_c3 = {"hold_cap": c3_hold, "zt_ride": c3_zt, "abn93": c3_zt, "max_zt_hold": 8}
    s4_t = abn_mod.run_leg(s4_raw[s4_m], stk_map, rst_map, ctx, cfg_s4, "S4_Pure", "t1_amt_yi")
    c3_t = abn_mod.run_leg(c3_raw[c3_m], stk_map, rst_map, ctx, cfg_c3, "C3_A14", "t1_min_abn_space")
    combo = pd.concat([s4_t, c3_t], ignore_index=True)
    combo = combo.sort_values(["buy_date", "code6", "leg"], ascending=[True, True, False]).drop_duplicates(["buy_date", "code6"], keep="first").reset_index(drop=True)
    return combo


def main() -> None:
    t0 = time.time()
    ctx = c26.load_market_context()
    cal, c3_ret = ctx["cal"], ctx["c3_ret"]
    s4_raw = pd.read_parquet(vc.CACHE_DIR / "s4_mother_pool.parquet")
    c3_raw = pd.read_parquet(vc.CACHE_DIR / "c3_mother_pool.parquet")
    stk_map, rst_map = vl.load_stk_and_rst(ctx, set(s4_raw["code6"]) | set(c3_raw["code6"]))

    wins = [("DEV_21_24", "2021-11-01", "2024-12-31"), ("P2_2025", "2025-01-01", "2025-12-31"),
            ("P3_2026", "2026-01-01", "2026-12-11"), ("P4_26H2", "2026-07-01", "2026-12-11"),
            ("E25_26", "2025-01-01", "2026-12-11"), ("ALL_5Y", "2021-11-01", "2026-12-11")]

    # 1. Leave-one-out ablation (for both GE1.3T and ALL)
    abl_specs = [
        ("OPT_GE13T_T2_ZT93", dict(sp_lo=0.01, c3_hold=2, c3_zt=True, use_a14_c3=True, use_ge13t=True)),
        ("ABL_NoGE13T_ALL", dict(sp_lo=0.01, c3_hold=2, c3_zt=True, use_a14_c3=True, use_ge13t=False)),
        ("ABL_C3_OldT3C", dict(sp_lo=0.01, c3_hold=3, c3_zt=False, use_a14_c3=True, use_ge13t=True)),
        ("ABL_C3_NoA14_Sp0", dict(sp_lo=0.01, c3_hold=2, c3_zt=True, use_a14_c3=False, use_ge13t=True)),
        ("ABL_SpFloor20", dict(sp_lo=2.0, c3_hold=2, c3_zt=True, use_a14_c3=True, use_ge13t=True)),
        ("ABL_S4Only_GE13T", None),
        ("ABL_C3Only_GE13T", None),
    ]
    abl_rows = []
    for nm, kw in abl_specs:
        if nm == "ABL_S4Only_GE13T":
            df = build_combo_df(s4_raw, c3_raw.iloc[0:0], stk_map, rst_map, ctx, use_ge13t=True)
        elif nm == "ABL_C3Only_GE13T":
            df = build_combo_df(s4_raw.iloc[0:0], c3_raw, stk_map, rst_map, ctx, use_ge13t=True)
        else:
            df = build_combo_df(s4_raw, c3_raw, stk_map, rst_map, ctx, **kw)
        for ns in (1, 2):
            res = ve.eval_windows_v3(df, cal, c3_ret, wins, n_slots=ns)
            r = {"variant": nm, "slots": ns, "pool_n": len(df)}
            for wnm, md in res.items():
                for k in ("exec_n", "wr%", "avg80%", "nav_120x", "mdd_120%", "exTop3_120x"):
                    r[f"{wnm}_{k}"] = md.get(k)
            abl_rows.append(r)
    abl_df = pd.DataFrame(abl_rows)
    abl_df.to_csv(vc.CACHE_DIR / "abn_combo_ablation.csv", index=False)
    print("=== abn_combo Leave-One-Out Ablation (1-slot) ===")
    print(abl_df[abl_df["slots"] == 1][["variant", "pool_n", "DEV_21_24_nav_120x", "E25_26_exec_n", "E25_26_wr%", "E25_26_nav_120x", "E25_26_mdd_120%", "E25_26_exTop3_120x"]].to_string(index=False))

    # 2. Neighbor plateau + cliff + CSCV PBO (around GE1.3T_T2_ZT93)
    cal_5y = [d for d in cal if "2021-11-01" <= d <= "2026-12-11"]
    neighbors = [
        ("N_center", 0.01, 12.0, 0.035, 0.90, 2),
        ("N_spLo1.5", 1.5, 12.0, 0.035, 0.90, 2),
        ("N_spLo2.0", 2.0, 12.0, 0.035, 0.90, 2),
        ("N_spHi10", 0.01, 10.0, 0.035, 0.90, 2),
        ("N_spHi14", 0.01, 14.0, 0.035, 0.90, 2),
        ("N_s4op3.0", 0.01, 12.0, 0.030, 0.90, 2),
        ("N_s4op4.0", 0.01, 12.0, 0.040, 0.90, 2),
        ("N_c3v85", 0.01, 12.0, 0.035, 0.85, 2),
        ("N_c3v95", 0.01, 12.0, 0.035, 0.95, 2),
        ("N_c3h3", 0.01, 12.0, 0.035, 0.90, 3),
        ("N_c3h4", 0.01, 12.0, 0.035, 0.90, 4),
    ]
    n_rows, curves = [], []
    for nm, slo, shi, s4op, c3v, c3h in neighbors:
        df = build_combo_df(s4_raw, c3_raw, stk_map, rst_map, ctx, sp_lo=slo, sp_hi=shi, s4_op=s4op, c3_vol=c3v, c3_hold=c3h, c3_zt=True, use_a14_c3=True, use_ge13t=True)
        res = ve.eval_windows_v3(df, cal, c3_ret, [("DEV_21_24", "2021-11-01", "2024-12-31"), ("E25_26", "2025-01-01", "2026-12-11"), ("ALL_5Y", "2021-11-01", "2026-12-11")], n_slots=1)
        pk = w3s.pick_nslot_fifo(df, n_slots=1, lock_same_stock=True)
        _, _, dr120 = w3s._daily_mtm_nav_mdd(pk, cal_5y, 1, 120.0)
        curves.append(dr120)
        n_rows.append({
            "neighbor": nm, "pool_n": len(df), "dev_120x": res["DEV_21_24"]["nav_120x"],
            "oos_120x": res["E25_26"]["nav_120x"], "oos_avg80": res["E25_26"]["avg80%"],
            "oos_ex3_120x": res["E25_26"]["exTop3_120x"],
            "pass": (res["DEV_21_24"]["nav_120x"] > 1.0) and (res["E25_26"]["nav_120x"] > 1.0) and (res["E25_26"]["exTop3_120x"] > 1.0),
        })
    ndf = pd.DataFrame(n_rows)
    ndf.to_csv(vc.CACHE_DIR / "abn_combo_plateau.csv", index=False)
    pbo = ve.compute_cscv_pbo(curves, n_slices=8)
    pass_rate = float(ndf["pass"].mean())
    c_avg = float(ndf.loc[ndf["neighbor"] == "N_center", "oos_avg80"].iloc[0])
    max_cliff = max(abs(float(x) - c_avg) for x in ndf["oos_avg80"])
    print(f"\n=== abn_combo Plateau: pass_rate={pass_rate:.3f} ({int(ndf['pass'].sum())}/{len(ndf)}), max_cliff_pp={max_cliff:.2f}, CSCV_PBO={pbo:.4f} ===")
    print(ndf.to_string(index=False))

    # 3. 2024-12-31 physical truncation drift & raw pool comparison
    df_full = build_combo_df(s4_raw, c3_raw, stk_map, rst_map, ctx, use_ge13t=True)
    stk_tr = {}
    for c, s in stk_map.items():
        cut_i = sum(1 for d in s["dates"] if d <= "2024-12-31")
        if cut_i <= 1:
            continue
        dts_c = s["dates"][:cut_i]
        stk_tr[c] = {"dates": dts_c, "d2i": {d: i for i, d in enumerate(dts_c)}, "mkt": s["mkt"],
                     **{k: s[k][:cut_i] for k in ("open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor", "is_zt", "is_dt", "is_yz")}}
    df_tr = build_combo_df(s4_raw[s4_raw["date"] <= "2024-12-31"], c3_raw[c3_raw["date"] <= "2024-12-31"], stk_tr, rst_map, ctx, use_ge13t=True)
    d_orig = df_full[df_full["exit_date"] <= "2024-12-31"].sort_values(["buy_date", "code6"]).reset_index(drop=True)
    d_tr = df_tr[df_tr["exit_date"] <= "2024-12-31"].sort_values(["buy_date", "code6"]).reset_index(drop=True)
    drift = float((d_orig["net_ret_080"] - d_tr["net_ret_080"]).abs().max()) if len(d_orig) == len(d_tr) and len(d_orig) > 0 else 999.0
    raw_oos = float(pd.concat([s4_raw[s4_raw["date"] >= "2025-01-01"]["ret"], c3_raw[c3_raw["date"] >= "2025-01-01"]["ret"]]).mean() * 100.0)
    opt_oos = float(df_full[df_full["buy_date"] >= "2025-01-01"]["net_ret_080"].mean() * 100.0)
    print(f"\n=== abn_combo Truncation Drift (n={len(d_orig)}): max|diff|={drift:.2e} | opt_oos_avg80={opt_oos:.2f}% | raw_mother_d0_avg={raw_oos:.2f}% ===")


if __name__ == "__main__":
    main()
