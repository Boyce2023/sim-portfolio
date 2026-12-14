#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""02_opt_abn_combo.py — V3.0 3-round optimization for Target 3: abn_combo (S4_Pure + C3)."""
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
import _v3_sim as vs  # noqa: E402
import _v3_eval as ve  # noqa: E402
import _v3_loader as vl  # noqa: E402
import _common_26h2 as c26  # noqa: E402
import _w3_sub_and_exits as w3s  # noqa: E402
import _opt_lib as ol  # noqa: E402


def run_leg(
    pool: pd.DataFrame, stk_map: dict, rst_map: dict, ctx: dict,
    cfg: dict[str, Any], leg_name: str, score_col: str,
) -> pd.DataFrame:
    bms = {"60": ctx["idx_maps"]["sh000002"], "00": ctx["idx_maps"]["sz399107"], "30": ctx["idx_maps"]["sz399102"], "68": ctx["idx_maps"]["sh000688"]}
    rows: list[dict[str, Any]] = []
    for r in pool.to_dict("records"):
        c6 = str(r["code6"]).zfill(6)
        bd = str(r["date"])[:10]
        stk = stk_map.get(c6)
        if stk is None or bd not in stk["d2i"]:
            continue
        b0 = stk["d2i"][bd]
        t10, t30 = rst_map.get(c6, ([], []))
        idx_m = bms.get(c6[:2], bms["00"])
        res = vs.sim_exit_daily(stk, b0, c6, idx_m, t10, t30, cfg, fee_rt=0.0080)
        if not res.get("ok"):
            continue
        gr = float(res["gross_ret"])
        rows.append({
            "strategy": leg_name, "leg": leg_name,
            "code6": c6, "name": str(r.get("name", "")), "mkt": str(r.get("mkt", "")),
            "sig_date": str(r["t1_date"])[:10], "buy_date": bd, "buy_hhmm": 925,
            "exit_date": res["exit_date"], "exit_hhmm": res["exit_hhmm"],
            "buy_px": res["buy_px"], "sell_px": res["sell_px"], "exit_reason": res["exit_reason"],
            "hold_days": res["hold_days"],
            "score": float(r.get(score_col, 0.0) if pd.notna(r.get(score_col, 0.0)) else 0.0),
            "gross_ret": gr,
            "net_ret_080": (1.0 + gr) * 0.992 - 1.0,
            "net_ret_120": (1.0 + gr) * 0.988 - 1.0,
            "net_ret_150": (1.0 + gr) * 0.985 - 1.0,
            "net_ret_200": (1.0 + gr) * 0.980 - 1.0,
            "hs_hold_ret": c26.calc_hs_hold_ret(str(r["t1_date"])[:10], res["exit_date"], ctx["idx_maps"]["sh000300"]),
            "mtm_pairs_json": res["mtm_pairs_json"],
            "t1_mkt_t": float(r.get("t1_mkt_t", np.nan)),
            "t1_min_abn_space": float(r.get("t1_min_abn_space", np.nan)),
            "open_ret": float(r.get("open_ret", np.nan)),
        })
    return pd.DataFrame(rows)


def eval_combo_variant(
    s4_df: pd.DataFrame, c3_df: pd.DataFrame, cal: list[str], c3_ret: dict[str, float],
    name: str, round_tag: str, sort_col: str = "score", sort_asc: bool = False,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    combo = pd.concat([s4_df, c3_df], ignore_index=True)
    combo = combo.sort_values(["buy_date", "code6", "leg"], ascending=[True, True, False]).drop_duplicates(["buy_date", "code6"], keep="first").reset_index(drop=True)
    if sort_col != "score":
        combo["score"] = combo[sort_col].fillna(0.0) if not sort_asc else -combo[sort_col].fillna(0.0)
    rows: list[dict[str, Any]] = []
    wins = [("DEV_21_24", "2021-11-01", "2024-12-31"), ("P2_2025", "2025-01-01", "2025-12-31"),
            ("P3_2026", "2026-01-01", "2026-12-11"), ("P4_26H2", "2026-07-01", "2026-12-11"),
            ("E25_26", "2025-01-01", "2026-12-11"), ("ALL_5Y", "2021-11-01", "2026-12-11")]
    for ns in (1, 2):
        res = ve.eval_windows_v3(combo, cal, c3_ret, wins, n_slots=ns, run_rand_on={"E25_26"})
        row: dict[str, Any] = {"variant": name, "round": round_tag, "slots": ns, "s4_n": len(s4_df), "c3_n": len(c3_df), "pool_n": len(combo)}
        for wnm, md in res.items():
            for k in ("exec_n", "wr%", "dew_avg80%", "avg80%", "med80%", "plr", "nav_80x", "nav_120x", "nav_150x", "nav_200x", "mdd_80%", "mdd_120%", "ex300_120_pp", "exTop1_80x", "exTop3_120x", "exTop1_stock_80x", "rand200_120_p10"):
                row[f"{wnm}_{k}"] = md.get(k)
        rows.append(row)
    return rows, combo


def main() -> None:
    t0 = time.time()
    ctx = c26.load_market_context()
    cal, c3_ret = ctx["cal"], ctx["c3_ret"]
    s4_raw = pd.read_parquet(vc.CACHE_DIR / "s4_mother_pool.parquet")
    c3_raw = pd.read_parquet(vc.CACHE_DIR / "c3_mother_pool.parquet")
    codes = set(s4_raw["code6"]) | set(c3_raw["code6"])
    stk_map, rst_map = vl.load_stk_and_rst(ctx, codes)

    # Strict baseline masks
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
    c3_a13_m = (
        (~c3_raw["zdjk_ext"])
        & c3_raw["t1_ds_zt"].between(3, 18) & c3_raw["t1_min_abn_space"].between(0.01, 12.0)
        & (c3_raw["t1_amt_vs_ma5"] <= 0.90) & c3_raw["open_ret"].between(-0.04, 0.02)
    )

    cfg_s4_base = {"hold_cap": 1, "zt_ride": True, "abn93": True, "d0_zt_only": True, "max_zt_hold": 8}
    cfg_c3_base = {"hold_cap": 3, "zt_ride": False, "abn93": False}

    mat_rows: list[dict[str, Any]] = []
    # Round 0: Baselines
    s4_b = run_leg(s4_raw[s4_base_m], stk_map, rst_map, ctx, cfg_s4_base, "S4_Pure", "t1_amt_yi")
    c3_b14 = run_leg(c3_raw[c3_a14_m], stk_map, rst_map, ctx, cfg_c3_base, "C3_A14", "t1_min_abn_space")
    c3_b13 = run_leg(c3_raw[c3_a13_m], stk_map, rst_map, ctx, cfg_c3_base, "C3_A13", "t1_min_abn_space")
    for lbl, s_df, c_df in [("BASE_S4_Only", s4_b, s4_b.iloc[0:0]), ("BASE_C3A14_Only", s4_b.iloc[0:0], c3_b14),
                             ("BASE_Combo_S4_C3A14", s4_b, c3_b14), ("BASE_Combo_S4_C3A13", s4_b, c3_b13)]:
        r, _ = eval_combo_variant(s_df, c_df, cal, c3_ret, lbl, "R0_BASE")
        mat_rows.extend(r)

    # Round 1: Entry & Physical De-risking (min_abn_space floor, lasa, miss_streak, 1.3T switch)
    for sp_lo in (1.5, 2.0, 2.5, 3.0):
        s4_sp = run_leg(s4_raw[s4_base_m & (s4_raw["t1_min_abn_space"] >= sp_lo)], stk_map, rst_map, ctx, cfg_s4_base, "S4_Pure", "t1_amt_yi")
        c3_sp14 = run_leg(c3_raw[c3_a14_m & (c3_raw["t1_min_abn_space"] >= sp_lo)], stk_map, rst_map, ctx, cfg_c3_base, "C3_A14", "t1_min_abn_space")
        c3_sp13 = run_leg(c3_raw[c3_a13_m & (c3_raw["t1_min_abn_space"] >= sp_lo)], stk_map, rst_map, ctx, cfg_c3_base, "C3_A13", "t1_min_abn_space")
        r1, _ = eval_combo_variant(s4_sp, c3_sp14, cal, c3_ret, f"R1_Sp{sp_lo}_A14", "R1_SPACE")
        r2, _ = eval_combo_variant(s4_sp, c3_sp13, cal, c3_ret, f"R1_Sp{sp_lo}_A13", "R1_SPACE")
        mat_rows.extend(r1 + r2)

    for lasa_thr in (15.0, 20.0, 25.0):
        s4_ls = run_leg(s4_raw[s4_base_m & (s4_raw["t1_lhb1d_lasa_lhb_pct"] < lasa_thr)], stk_map, rst_map, ctx, cfg_s4_base, "S4_Pure", "t1_amt_yi")
        c3_ls = run_leg(c3_raw[c3_a14_m & (c3_raw["t1_lhb1d_lasa_lhb_pct"] < lasa_thr)], stk_map, rst_map, ctx, cfg_c3_base, "C3_A14", "t1_min_abn_space")
        r, _ = eval_combo_variant(s4_ls, c3_ls, cal, c3_ret, f"R1_NoLasa{int(lasa_thr)}_A14", "R1_LASA")
        mat_rows.extend(r)

    for ms_hi in (0, 1, 2):
        s4_ms = run_leg(s4_raw[s4_base_m & (s4_raw["t1_wave_miss_streak"].fillna(0) <= ms_hi)], stk_map, rst_map, ctx, cfg_s4_base, "S4_Pure", "t1_amt_yi")
        c3_ms = run_leg(c3_raw[c3_a14_m & (c3_raw["t1_wave_miss_streak"].fillna(0) <= ms_hi)], stk_map, rst_map, ctx, cfg_c3_base, "C3_A14", "t1_min_abn_space")
        r, _ = eval_combo_variant(s4_ms, c3_ms, cal, c3_ret, f"R1_MissLe{ms_hi}_A14", "R1_MISS")
        mat_rows.extend(r)

    for mt in (1.2, 1.3, 1.5):
        s4_mt = run_leg(s4_raw[s4_base_m & (s4_raw["t1_mkt_t"] >= mt)], stk_map, rst_map, ctx, cfg_s4_base, "S4_Pure", "t1_amt_yi")
        c3_mt = run_leg(c3_raw[c3_a14_m & (c3_raw["t1_mkt_t"] >= mt)], stk_map, rst_map, ctx, cfg_c3_base, "C3_A14", "t1_min_abn_space")
        r, _ = eval_combo_variant(s4_mt, c3_mt, cal, c3_ret, f"R1_MktT{mt:.1f}_A14", "R1_MKT")
        mat_rows.extend(r)

    # Round 3: Exit Trees (S4 & C3 systematic exit upgrades!)
    s4_exits = {
        "S4_ZT93": {"hold_cap": 1, "zt_ride": True, "abn93": True, "d0_zt_only": True},
        "S4_ZT93_D0Cut3": {"hold_cap": 1, "zt_ride": True, "abn93": True, "d0_zt_only": True, "d0_cut": -0.03},
        "S4_ZT93_D0Cut4": {"hold_cap": 1, "zt_ride": True, "abn93": True, "d0_zt_only": True, "d0_cut": -0.04},
        "S4_ZT93_D0Cut5": {"hold_cap": 1, "zt_ride": True, "abn93": True, "d0_zt_only": True, "d0_cut": -0.05},
        "S4_ZT93_D0Cut4_SL6": {"hold_cap": 1, "zt_ride": True, "abn93": True, "d0_zt_only": True, "d0_cut": -0.04, "dk_open_sl": -0.06},
    }
    c3_exits = {
        "C3_T3C": {"hold_cap": 3, "zt_ride": False, "abn93": False},
        "C3_T2C_ZT93": {"hold_cap": 2, "zt_ride": True, "abn93": True},
        "C3_T3C_ZT93": {"hold_cap": 3, "zt_ride": True, "abn93": True},
        "C3_T4C_ZT93": {"hold_cap": 4, "zt_ride": True, "abn93": True},
        "C3_T3_ZT93_D0Cut3": {"hold_cap": 3, "zt_ride": True, "abn93": True, "d0_cut": -0.03},
        "C3_T3_ZT93_D0Cut4": {"hold_cap": 3, "zt_ride": True, "abn93": True, "d0_cut": -0.04},
        "C3_T3_ZT93_D0Cut5": {"hold_cap": 3, "zt_ride": True, "abn93": True, "d0_cut": -0.05},
        "C3_T3_ZT93_D0C4_OSL5": {"hold_cap": 3, "zt_ride": True, "abn93": True, "d0_cut": -0.04, "dk_open_sl": -0.05, "dk_close_cut": -0.05},
        "C3_T3_ZT93_D0C4_Tr8_5": {"hold_cap": 3, "zt_ride": True, "abn93": True, "d0_cut": -0.04, "dk_open_sl": -0.05, "trail_trig": 0.08, "trail_dd": 0.05},
        "C3_T2_ZT93_D0C4_OSL5": {"hold_cap": 2, "zt_ride": True, "abn93": True, "d0_cut": -0.04, "dk_open_sl": -0.05},
        "C3_T4_ZT93_D0C4_OSL5": {"hold_cap": 4, "zt_ride": True, "abn93": True, "d0_cut": -0.04, "dk_open_sl": -0.05, "dk_close_cut": -0.05},
    }
    for snm, scfg in s4_exits.items():
        s4_e = run_leg(s4_raw[s4_base_m], stk_map, rst_map, ctx, scfg, "S4_Pure", "t1_amt_yi")
        r_solo, _ = eval_combo_variant(s4_e, s4_e.iloc[0:0], cal, c3_ret, f"R3_Solo_{snm}", "R3_S4_EXIT")
        mat_rows.extend(r_solo)
    for cnm, ccfg in c3_exits.items():
        c3_e14 = run_leg(c3_raw[c3_a14_m], stk_map, rst_map, ctx, ccfg, "C3_A14", "t1_min_abn_space")
        c3_e13 = run_leg(c3_raw[c3_a13_m & (c3_raw["t1_min_abn_space"] >= 2.0)], stk_map, rst_map, ctx, ccfg, "C3_A13_Sp2", "t1_min_abn_space")
        r_c14, _ = eval_combo_variant(c3_e14.iloc[0:0], c3_e14, cal, c3_ret, f"R3_Solo14_{cnm}", "R3_C3_EXIT")
        r_c13, _ = eval_combo_variant(c3_e13.iloc[0:0], c3_e13, cal, c3_ret, f"R3_Solo13Sp2_{cnm}", "R3_C3_EXIT")
        mat_rows.extend(r_c14 + r_c13)

    # Joint combinations of promising exits
    for snm in ("S4_ZT93", "S4_ZT93_D0Cut4", "S4_ZT93_D0Cut4_SL6"):
        s4_e = run_leg(s4_raw[s4_base_m], stk_map, rst_map, ctx, s4_exits[snm], "S4_Pure", "t1_amt_yi")
        for cnm in ("C3_T3C_ZT93", "C3_T3_ZT93_D0Cut4", "C3_T3_ZT93_D0C4_OSL5", "C3_T3_ZT93_D0C4_Tr8_5", "C3_T2_ZT93_D0C4_OSL5", "C3_T4_ZT93_D0C4_OSL5"):
            c3_e14 = run_leg(c3_raw[c3_a14_m], stk_map, rst_map, ctx, c3_exits[cnm], "C3_A14", "t1_min_abn_space")
            r_j, _ = eval_combo_variant(s4_e, c3_e14, cal, c3_ret, f"J14_{snm}__{cnm}", "R3_JOINT")
            mat_rows.extend(r_j)

    mat_df = pd.DataFrame(mat_rows)
    mat_df.to_csv(vc.CACHE_DIR / "abn_combo_r1_r3_scan.csv", index=False)
    print(f"[02_opt_abn_combo scan DONE in {time.time()-t0:.1f}s] rows={len(mat_df)}")
    s1 = mat_df[mat_df["slots"] == 1]
    cols = ["variant", "pool_n", "E25_26_exec_n", "E25_26_wr%", "E25_26_avg80%", "E25_26_nav_80x", "E25_26_nav_120x", "E25_26_mdd_120%", "E25_26_exTop3_120x", "E25_26_rand200_120_p10", "P2_2025_nav_120x", "P3_2026_nav_120x", "P4_26H2_nav_120x"]
    print(s1.sort_values("E25_26_nav_120x", ascending=False).head(25)[cols].to_string(index=False))


if __name__ == "__main__":
    main()
