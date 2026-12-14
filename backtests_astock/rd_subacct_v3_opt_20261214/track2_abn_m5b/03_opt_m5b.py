#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""03_opt_m5b.py — V3.0 IS(21-23)/VAL(24)/VAULT(25-26) optimization for Target 4: D1_M5b."""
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


def run_m5b_variant(
    pool: pd.DataFrame, stk_map: dict, rst_map: dict, ctx: dict,
    cfg: dict[str, Any], score_col: str = "t1_yz_cum_pos_net_20d",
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
            "strategy": "D1_M5b", "code6": c6, "name": str(r.get("name", "")), "mkt": str(r.get("mkt", "")),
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
            "t1_vol_ratio_5d": float(r.get("t1_vol_ratio_5d", np.nan)),
            "t0_open_ret": float(r.get("t0_open_ret", np.nan)),
        })
    return pd.DataFrame(rows)


def eval_m5b_variant(
    df: pd.DataFrame, cal: list[str], c3_ret: dict[str, float],
    name: str, round_tag: str, windows: list[tuple[str, str, str]],
    run_rand_on: set[str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ns in (1, 2):
        res = ve.eval_windows_v3(df, cal, c3_ret, windows, n_slots=ns, run_rand_on=run_rand_on)
        row: dict[str, Any] = {"variant": name, "round": round_tag, "slots": ns, "pool_n": len(df)}
        for wnm, md in res.items():
            for k in ("exec_n", "wr%", "dew_avg80%", "avg80%", "med80%", "plr", "nav_80x", "nav_120x", "nav_150x", "nav_200x", "mdd_80%", "mdd_120%", "ex300_120_pp", "exTop1_80x", "exTop3_120x", "exTop1_stock_80x", "rand200_120_p10"):
                row[f"{wnm}_{k}"] = md.get(k)
        rows.append(row)
    return rows


def main() -> None:
    t0 = time.time()
    ctx = c26.load_market_context()
    cal, c3_ret = ctx["cal"], ctx["c3_ret"]
    m_raw = pd.read_parquet(vc.CACHE_DIR / "m5b_mother_pool.parquet")
    stk_map, rst_map = vl.load_stk_and_rst(ctx, set(m_raw["code6"]))

    is_s4 = m_raw["t1_days_since_zt"].isin([1, 2]) & (m_raw["t1_real_turn"] > 35.0) & m_raw["t1_min_abn_space"].between(0.01, 12.0)
    base_m = (
        m_raw["a14_pass"].fillna(False) & (~m_raw["zdjk_ext"])
        & (m_raw["t1_amt_20d_max"] >= 20.0) & (~is_s4)
        & m_raw["t1_days_since_anchor_50m"].between(1, 25)
        & m_raw["t1_min_abn_space"].between(0.01, 15.0)
        & (m_raw["t1_vol_ratio_5d"] >= 1.20)
        & m_raw["t0_open_ret"].between(-0.03, 0.03)
    )
    cfg_t1c = {"hold_cap": 1, "zt_ride": False, "abn93": False}

    # Phase 1: Strictly IS(2021-2023) + VAL(2024) development (ZERO VAULT peeking!)
    dev_wins = [("IS_21_23", "2021-11-01", "2023-12-31"), ("VAL_2024", "2024-01-01", "2024-12-31"), ("DEV_21_24", "2021-11-01", "2024-12-31")]
    all_wins = [("P1a_Pre924", "2021-11-01", "2024-09-23"), ("P1b_924", "2024-09-24", "2024-10-31"),
                ("IS_21_23", "2021-11-01", "2023-12-31"), ("VAL_2024", "2024-01-01", "2024-12-31"),
                ("DEV_21_24", "2021-11-01", "2024-12-31"), ("P2_2025", "2025-01-01", "2025-12-31"),
                ("P3_2026", "2026-01-01", "2026-12-11"), ("P4_26H2", "2026-07-01", "2026-12-11"),
                ("E25_26", "2025-01-01", "2026-12-11"), ("ALL_5Y", "2021-11-01", "2026-12-11")]

    # Round 1 & 2 specs (entry & de-risking)
    specs_r12: list[tuple[str, str, pd.Series, str]] = [
        ("R0_Base_M5b", "R0_BASE", base_m, "t1_yz_cum_pos_net_20d"),
        ("R1_Sp2.0_15", "R1_SPACE", base_m & (m_raw["t1_min_abn_space"] >= 2.0), "t1_yz_cum_pos_net_20d"),
        ("R1_Sp2.5_15", "R1_SPACE", base_m & (m_raw["t1_min_abn_space"] >= 2.5), "t1_yz_cum_pos_net_20d"),
        ("R1_Sp3.0_15", "R1_SPACE", base_m & (m_raw["t1_min_abn_space"] >= 3.0), "t1_yz_cum_pos_net_20d"),
        ("R1_Sp2.0_12", "R1_SPACE", base_m & m_raw["t1_min_abn_space"].between(2.0, 12.0), "t1_yz_cum_pos_net_20d"),
        ("R1_Sp2.0_18", "R1_SPACE", m_raw["a14_pass"].fillna(False) & (~m_raw["zdjk_ext"]) & (m_raw["t1_amt_20d_max"] >= 20.0) & (~is_s4) & m_raw["t1_days_since_anchor_50m"].between(1, 25) & m_raw["t1_min_abn_space"].between(2.0, 18.0) & (m_raw["t1_vol_ratio_5d"] >= 1.20) & m_raw["t0_open_ret"].between(-0.03, 0.03), "t1_yz_cum_pos_net_20d"),
        ("R1_VR1.10", "R1_VR", m_raw["a14_pass"].fillna(False) & (~m_raw["zdjk_ext"]) & (m_raw["t1_amt_20d_max"] >= 20.0) & (~is_s4) & m_raw["t1_days_since_anchor_50m"].between(1, 25) & m_raw["t1_min_abn_space"].between(0.01, 15.0) & (m_raw["t1_vol_ratio_5d"] >= 1.10) & m_raw["t0_open_ret"].between(-0.03, 0.03), "t1_yz_cum_pos_net_20d"),
        ("R1_VR1.30", "R1_VR", base_m & (m_raw["t1_vol_ratio_5d"] >= 1.30), "t1_yz_cum_pos_net_20d"),
        ("R1_Op_m25_p25", "R1_OPEN", base_m & m_raw["t0_open_ret"].between(-0.025, 0.025), "t1_yz_cum_pos_net_20d"),
        ("R1_Op_m35_p35", "R1_OPEN", m_raw["a14_pass"].fillna(False) & (~m_raw["zdjk_ext"]) & (m_raw["t1_amt_20d_max"] >= 20.0) & (~is_s4) & m_raw["t1_days_since_anchor_50m"].between(1, 25) & m_raw["t1_min_abn_space"].between(0.01, 15.0) & (m_raw["t1_vol_ratio_5d"] >= 1.20) & m_raw["t0_open_ret"].between(-0.035, 0.035), "t1_yz_cum_pos_net_20d"),
        ("R1_Amt25", "R1_AMT", base_m & (m_raw["t1_amt_20d_max"] >= 25.0), "t1_yz_cum_pos_net_20d"),
        ("R2_NoLasa20", "R2_LASA", base_m & (m_raw["t1_lhb1d_lasa_lhb_pct"] < 20.0), "t1_yz_cum_pos_net_20d"),
        ("R2_NoLasa15", "R2_LASA", base_m & (m_raw["t1_lhb1d_lasa_lhb_pct"] < 15.0), "t1_yz_cum_pos_net_20d"),
        ("R2_LasaM5_lt5", "R2_LASA", base_m & (m_raw["t1_lasa_amt_pct_mean5"].fillna(0) < 5.0), "t1_yz_cum_pos_net_20d"),
        ("R2_Miss0", "R2_WAVE", base_m & (m_raw["t1_wave_miss_streak"].fillna(0) == 0), "t1_yz_cum_pos_net_20d"),
        ("R2_MissLe1", "R2_WAVE", base_m & (m_raw["t1_wave_miss_streak"].fillna(0) <= 1), "t1_yz_cum_pos_net_20d"),
        ("R2_Pure1DYz", "R2_LHB", base_m & (m_raw["t1_lhb1d_yz_pos_net_yi"] >= 0.30), "t1_yz_cum_pos_net_20d"),
        ("R2_SortAmt", "R2_SORT", base_m, "t1_amt_yi"),
        ("R2_SortVR", "R2_SORT", base_m, "t1_vol_ratio_5d"),
    ]

    dev_rows: list[dict[str, Any]] = []
    for nm, rt, mk, sc in specs_r12:
        tdf = run_m5b_variant(m_raw[mk], stk_map, rst_map, ctx, cfg_t1c, score_col=sc)
        dev_rows.extend(eval_m5b_variant(tdf, cal, c3_ret, nm, rt, dev_wins))

    # Round 3: Exit Trees evaluated on DEV (2021-2024)
    exit_cfgs = {
        "E0_T1C": {"hold_cap": 1, "zt_ride": False, "abn93": False},
        "E1_ZT93": {"hold_cap": 1, "zt_ride": True, "abn93": True, "d0_zt_only": True},
        "E2_ZT93_D0Cut3": {"hold_cap": 1, "zt_ride": True, "abn93": True, "d0_zt_only": True, "d0_cut": -0.03},
        "E2_ZT93_D0Cut4": {"hold_cap": 1, "zt_ride": True, "abn93": True, "d0_zt_only": True, "d0_cut": -0.04},
        "E2_ZT93_D0Cut5": {"hold_cap": 1, "zt_ride": True, "abn93": True, "d0_zt_only": True, "d0_cut": -0.05},
        "E3_ZT93_D0C4_OSL5": {"hold_cap": 1, "zt_ride": True, "abn93": True, "d0_zt_only": True, "d0_cut": -0.04, "dk_open_sl": -0.05},
        "E4_T2_ZT93_D0C4": {"hold_cap": 2, "zt_ride": True, "abn93": True, "d0_cut": -0.04, "dk_open_sl": -0.05},
        "E4_T2_ZT93_D0C4_Tr8_5": {"hold_cap": 2, "zt_ride": True, "abn93": True, "d0_cut": -0.04, "dk_open_sl": -0.05, "trail_trig": 0.08, "trail_dd": 0.05},
        "E5_T3_ZT93_D0C4_OSL5": {"hold_cap": 3, "zt_ride": True, "abn93": True, "d0_cut": -0.04, "dk_open_sl": -0.05, "dk_close_cut": -0.04},
    }
    for enm, ecfg in exit_cfgs.items():
        tdf = run_m5b_variant(m_raw[base_m], stk_map, rst_map, ctx, ecfg)
        dev_rows.extend(eval_m5b_variant(tdf, cal, c3_ret, f"R3_{enm}", "R3_EXIT", dev_wins))
        tdf_sp = run_m5b_variant(m_raw[base_m & (m_raw["t1_min_abn_space"] >= 2.0)], stk_map, rst_map, ctx, ecfg)
        dev_rows.extend(eval_m5b_variant(tdf_sp, cal, c3_ret, f"R3_Sp2_{enm}", "R3_EXIT_SP2", dev_wins))

    dev_df = pd.DataFrame(dev_rows)
    dev_df.to_csv(vc.CACHE_DIR / "m5b_dev_scan.csv", index=False)
    print(f"[03_opt_m5b DEV scan DONE in {time.time()-t0:.1f}s] rows={len(dev_df)}")
    d2 = dev_df[dev_df["slots"] == 2]
    cols = ["variant", "pool_n", "IS_21_23_exec_n", "IS_21_23_nav_120x", "VAL_2024_exec_n", "VAL_2024_nav_120x", "DEV_21_24_wr%", "DEV_21_24_nav_120x", "DEV_21_24_mdd_120%", "DEV_21_24_exTop3_120x"]
    print("=== DEV (IS 21-23 + VAL 24, 2-slot) Top 20 ===")
    print(d2.sort_values("DEV_21_24_nav_120x", ascending=False).head(20)[cols].to_string(index=False))

    # Phase 2: One-shot VAULT (2025-2026) blind evaluation across key baselines & top DEV winners
    unbox_specs = [
        ("BASE_M5b_T1C", base_m, cfg_t1c, "t1_yz_cum_pos_net_20d"),
        ("OPT_M5b_ZT93", base_m, exit_cfgs["E1_ZT93"], "t1_yz_cum_pos_net_20d"),
        ("OPT_M5b_ZT93_D0C4", base_m, exit_cfgs["E2_ZT93_D0Cut4"], "t1_yz_cum_pos_net_20d"),
        ("OPT_M5b_ZT93_D0C4_OSL5", base_m, exit_cfgs["E3_ZT93_D0C4_OSL5"], "t1_yz_cum_pos_net_20d"),
        ("OPT_M5b_Sp2_ZT93_D0C4_OSL5", base_m & (m_raw["t1_min_abn_space"] >= 2.0), exit_cfgs["E3_ZT93_D0C4_OSL5"], "t1_yz_cum_pos_net_20d"),
        ("OPT_M5b_Sp2_T2_ZT93_D0C4", base_m & (m_raw["t1_min_abn_space"] >= 2.0), exit_cfgs["E4_T2_ZT93_D0C4"], "t1_yz_cum_pos_net_20d"),
        ("OPT_M5b_NoLasa20_ZT93_D0C4", base_m & (m_raw["t1_lhb1d_lasa_lhb_pct"] < 20.0), exit_cfgs["E2_ZT93_D0Cut4"], "t1_yz_cum_pos_net_20d"),
    ]
    full_rows: list[dict[str, Any]] = []
    for nm, mk, ecfg, sc in unbox_specs:
        tdf = run_m5b_variant(m_raw[mk], stk_map, rst_map, ctx, ecfg, score_col=sc)
        full_rows.extend(eval_m5b_variant(tdf, cal, c3_ret, nm, "VAULT_UNBOX", all_wins, run_rand_on={"ALL_5Y", "E25_26"}))
    full_df = pd.DataFrame(full_rows)
    full_df.to_csv(vc.CACHE_DIR / "m5b_vault_unbox.csv", index=False)
    print("\n=== VAULT UNBOX (ALL_5Y + 5 periods, 2-slot & 1-slot) ===")
    vcols = ["variant", "slots", "ALL_5Y_exec_n", "ALL_5Y_nav_120x", "P1a_Pre924_nav_120x", "P2_2025_nav_120x", "P3_2026_nav_120x", "P4_26H2_nav_120x", "E25_26_nav_120x", "ALL_5Y_mdd_120%", "ALL_5Y_exTop3_120x", "ALL_5Y_rand200_120_p10"]
    print(full_df[vcols].to_string(index=False))


if __name__ == "__main__":
    main()
