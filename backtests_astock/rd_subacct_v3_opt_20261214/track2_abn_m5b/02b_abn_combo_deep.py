#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""02b_abn_combo_deep.py — Joint combinations (S4_ZT93 + C3_T2/T3/T4_ZT93) x Sp2.0 x 1.3T switch x sorting + ablation."""
from __future__ import annotations

import os, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import _v3_common as vc  # noqa: E402
import _v3_loader as vl  # noqa: E402
import _common_26h2 as c26  # noqa: E402
from importlib import import_module
abn_mod = import_module("02_opt_abn_combo")


def main() -> None:
    t0 = time.time()
    ctx = c26.load_market_context()
    cal, c3_ret = ctx["cal"], ctx["c3_ret"]
    s4_raw = pd.read_parquet(vc.CACHE_DIR / "s4_mother_pool.parquet")
    c3_raw = pd.read_parquet(vc.CACHE_DIR / "c3_mother_pool.parquet")
    stk_map, rst_map = vl.load_stk_and_rst(ctx, set(s4_raw["code6"]) | set(c3_raw["code6"]))

    s4_base_m = (
        (~s4_raw["zdjk_ext"]) & s4_raw["t1_ds_zt"].between(1, 2)
        & (s4_raw["t1_amt_yi"] >= 8.0) & (s4_raw["t1_real_turn"] > 35.0)
        & (s4_raw["t1_reg_risk_10d"].fillna(0) > 0)
        & s4_raw["t1_min_abn_space"].between(0.01, 12.0)
        & s4_raw["open_ret"].between(-0.035 - 1e-9, 0.035 + 1e-9)
    )
    c3_a14_m = (
        (~c3_raw["zdjk_ext"]) & c3_raw["a14_pass"].fillna(False)
        & c3_raw["t1_ds_zt"].between(3, 18) & c3_raw["t1_min_abn_space"].between(0.01, 12.0)
        & (c3_raw["t1_amt_vs_ma5"] <= 0.90) & c3_raw["open_ret"].between(-0.04, 0.02)
    )

    cfg_s4 = {"hold_cap": 1, "zt_ride": True, "abn93": True, "d0_zt_only": True, "max_zt_hold": 8}
    c3_cfgs = {
        "T3C": {"hold_cap": 3, "zt_ride": False, "abn93": False},
        "T2_ZT93": {"hold_cap": 2, "zt_ride": True, "abn93": True, "max_zt_hold": 8},
        "T3_ZT93": {"hold_cap": 3, "zt_ride": True, "abn93": True, "max_zt_hold": 8},
        "T4_ZT93": {"hold_cap": 4, "zt_ride": True, "abn93": True, "max_zt_hold": 8},
        "T2_ZT93_SL6": {"hold_cap": 2, "zt_ride": True, "abn93": True, "dk_open_sl": -0.06, "max_zt_hold": 8},
        "T3_ZT93_SL6": {"hold_cap": 3, "zt_ride": True, "abn93": True, "dk_open_sl": -0.06, "max_zt_hold": 8},
    }

    rows: list[dict[str, Any]] = []
    for sp_lo in (0.01, 1.5, 2.0, 2.5):
        s4_f = s4_raw[s4_base_m & (s4_raw["t1_min_abn_space"] >= sp_lo)]
        c3_f = c3_raw[c3_a14_m & (c3_raw["t1_min_abn_space"] >= sp_lo)]
        s4_t = abn_mod.run_leg(s4_f, stk_map, rst_map, ctx, cfg_s4, "S4_Pure", "t1_amt_yi")
        for cnm, ccfg in c3_cfgs.items():
            if sp_lo in (1.5, 2.5) and cnm not in ("T2_ZT93", "T3_ZT93"):
                continue
            c3_t = abn_mod.run_leg(c3_f, stk_map, rst_map, ctx, ccfg, "C3_A14", "t1_min_abn_space")
            for mt_lbl, mt_lo in [("ALL", 0.0), ("GE1.3T", 1.3)]:
                s4_m = s4_t[s4_t["t1_mkt_t"] >= mt_lo] if mt_lo > 0 else s4_t
                c3_m = c3_t[c3_t["t1_mkt_t"] >= mt_lo] if mt_lo > 0 else c3_t
                r, _ = abn_mod.eval_combo_variant(s4_m, c3_m, cal, c3_ret, f"Sp{sp_lo}_{cnm}_{mt_lbl}", "DEEP")
                rows.extend(r)

    # Sorting check on Sp2.0_T2_ZT93 and Sp2.0_T3_ZT93
    s4_sp2 = abn_mod.run_leg(s4_raw[s4_base_m & (s4_raw["t1_min_abn_space"] >= 2.0)], stk_map, rst_map, ctx, cfg_s4, "S4_Pure", "t1_amt_yi")
    c3_sp2_t2 = abn_mod.run_leg(c3_raw[c3_a14_m & (c3_raw["t1_min_abn_space"] >= 2.0)], stk_map, rst_map, ctx, c3_cfgs["T2_ZT93"], "C3_A14", "t1_min_abn_space")
    c3_sp2_t2["score_s4prio"] = 0.0
    s4_sp2["score_s4prio"] = 1e6 + s4_sp2["score"]
    r_p1, _ = abn_mod.eval_combo_variant(s4_sp2, c3_sp2_t2, cal, c3_ret, "Sp2.0_T2_ZT93_S4Prio", "SORT", sort_col="score_s4prio")
    rows.extend(r_p1)
    r_p2, _ = abn_mod.eval_combo_variant(s4_sp2, c3_sp2_t2, cal, c3_ret, "Sp2.0_T2_ZT93_SafeSp", "SORT", sort_col="t1_min_abn_space")
    rows.extend(r_p2)

    df = pd.DataFrame(rows)
    df.to_csv(vc.CACHE_DIR / "abn_combo_deep.csv", index=False)
    cols = ["variant", "slots", "pool_n", "DEV_21_24_nav_120x", "E25_26_exec_n", "E25_26_wr%", "E25_26_avg80%", "E25_26_nav_120x", "E25_26_mdd_120%", "E25_26_exTop3_120x", "E25_26_rand200_120_p10", "P2_2025_nav_120x", "P3_2026_nav_120x", "P4_26H2_nav_120x"]
    print(f"[02b DONE in {time.time()-t0:.1f}s]")
    print("=== 1-SLOT ===")
    print(df[df["slots"] == 1][cols].to_string(index=False))
    print("\n=== 2-SLOT ===")
    print(df[df["slots"] == 2][cols].to_string(index=False))


if __name__ == "__main__":
    main()
