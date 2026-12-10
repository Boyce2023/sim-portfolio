#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_wave5b_audit.py — Wave 5B Ultimate Day-by-Day Forward-Mirror Full Portfolio Audit."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _fm_pit_audit as pa  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _fm_reporting as rep  # noqa: E402
import _w4a_builder as wb  # noqa: E402
import step1_h7_s43_abn_filters as h7  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
import step4_layer3_merged_s42_and_stress as s4  # noqa: E402


def _build_2124_df(comp: dict[str, Any], cfg: dict[str, bool], fm: str, lo_dt: str) -> tuple[pd.DataFrame, dict[str, float], dict[str, float] | None]:
    fi = 0 if fm == "030" else 1
    base9 = comp["pack"]["d30_9"] if fm == "030" else comp["pack"]["d80_9"]
    non20 = base9[(~base9["sid"].isin(wb.RANGLU_SIDS)) & (base9["buy_date"] < "2025-01-01")].copy()
    if cfg.get("s4_u3_34_dt17", False):
        r34 = [r for r in comp["o34_d"][fi] if r["buy_date"] < "2025-01-01"]
        non20 = pd.concat([non20[non20["sid"] != "s_3to4"], pd.DataFrame(r34)], ignore_index=True)
    if cfg.get("s4_u3_45_hq", False):
        r45 = [r for r in comp["o45_h"][fi] if r["buy_date"] < "2025-01-01"]
        non20 = pd.concat([non20[non20["sid"] != "s_4to5"], pd.DataFrame(r45)], ignore_index=True)

    rules = wb.W1_RULES if cfg.get("s2_u1_abn", False) else []
    vetol4 = bool(cfg.get("s3_u2_vetol4", False))
    if rules or vetol4:
        non20 = non20[~h7.build_filter_mask(non20, rules, vetol4)].copy()

    fee = 0.0030 if fm == "030" else 0.0080
    df20 = fe.build_2124_20cm_rows_full(comp["pack"], comp["assets"], bool(cfg.get("s5_u4_drop_l2_abear", False)), fee, lo_dt)
    if cfg.get("s5_u4_sw2", False):
        is_l14 = df20["sid"].isin(["s_20cm_l1_lowopen", "s_20cm_l4_v11"]).to_numpy(bool)
        df20 = df20[~(is_l14 & (df20["sw2_max_stk"].fillna(0.0).to_numpy(float) >= 4.0))].copy()
    if rules or vetol4:
        df20 = df20[~h7.build_filter_mask(df20, rules, vetol4)].copy()

    out = pd.concat([non20, df20], ignore_index=True).reset_index(drop=True)
    sub_p = wb.P421 if cfg.get("s5_u4_prio421", False) else None
    return out, dict(s4.S42_PRIO), sub_p


def _strip_luck_forward(
    assets: dict[str, Any], base_df80: pd.DataFrame, base_tdf: pd.DataFrame,
    var_df30: pd.DataFrame, var_df80: pd.DataFrame, var_tdf: pd.DataFrame,
    pmap_v: dict[str, float], sub_p_v: dict[str, float] | None,
    cal: list[str], prev_map: dict[str, str], hs300_map: dict[str, float],
    zdjk_fn, apply_zdjk: bool, apply_u6: bool, mkt_amt_map: dict[str, float],
) -> dict[str, Any]:
    b_keys = {(r.buy_date, r.sid, r.code6): (r.name, float(r.net_ret)) for r in base_tdf.itertuples(index=False)}
    v_keys = {(r.buy_date, r.sid, r.code6): (r.name, float(r.net_ret)) for r in var_tdf.itertuples(index=False)}
    b_pool = {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6))
              for r in base_df80[~base_df80["is_untrig"].fillna(False)].itertuples(index=False)}
    dr = sorted(set(b_keys) - set(v_keys))
    ad = sorted(set(v_keys) - set(b_keys))
    dr_dts = {k[0] for k in dr}
    same_dt_adds, unlock_adds, cascade_adds, non_same_dt = [], [], [], []
    for k in ad:
        if k[0] in dr_dts:
            same_dt_adds.append(k)
        elif k[1] == "s_abn12" or (k not in b_pool):
            unlock_adds.append(k)
        else:
            cascade_adds.append(k)
        if k[0] not in dr_dts and k[1] != "s_abn12":
            non_same_dt.append(k)

    rk_v = s2b.make_custom_rank_key(pmap_v, "s4_default", sub_p_v)
    raw_nav = float(np.prod(1.0 + var_tdf["net_ret"].to_numpy(float))) if not var_tdf.empty else 1.0
    out: dict[str, Any] = {
        "drop_n": len(dr), "add_n": len(ad),
        "same_dt_swap_n": len(same_dt_adds), "direct_unlock_n": len(unlock_adds), "cascade_bridge_n": len(cascade_adds),
        "raw_nav80x": round(raw_nav, 2),
    }
    pos_adds = [k for k in sorted(ad, key=lambda x: v_keys[x][1], reverse=True) if v_keys[k][1] > 0]
    for tag, blk in [("stripTop1", pos_adds[:1]), ("stripCascade", cascade_adds), ("stripAllNonSameDt", non_same_dt)]:
        if not blk:
            out[f"{tag}_80x"] = round(raw_nav, 2)
            continue
        bset = set(blk)
        m3 = pd.Series(list(zip(var_df30["buy_date"].astype(str), var_df30["sid"].astype(str), var_df30["code6"].astype(str)))).isin(bset).to_numpy(bool)
        m8 = pd.Series(list(zip(var_df80["buy_date"].astype(str), var_df80["sid"].astype(str), var_df80["code6"].astype(str)))).isin(bset).to_numpy(bool)
        rs80 = fe.run_daybyday_forward_mirror(
            assets, var_df80[~m8], rk_v, cal, prev_map, hs300_map, "080",
            zdjk_fn=zdjk_fn, apply_u1_zdjk=apply_zdjk, apply_u6_5ban_amt=apply_u6, mkt_amt_map=mkt_amt_map,
        )
        out[f"{tag}_80x"] = round(float(np.prod(1.0 + rs80["dr"])), 2)
    return out


def main() -> None:
    t0 = time.time()
    print("[Wave5B] Loading raw PIT tables & Wave4A bundle...", flush=True)
    raw_pit = pa.recompute_causal_sfc_tables()
    zd_df = pa.load_zdjk_records()
    zdjk_fn = pa.make_strict_zdjk_checker(zd_df)
    comp = wb.load_w4a_bundle()
    assets = comp["assets"]
    cal_all = raw_pit["cal_all"]
    prev_all = {cal_all[i]: cal_all[i - 1] for i in range(1, len(cal_all))}
    # Backfill 2021..2024 missing sig_date / ABN / ice features in pack & o34_d / o45_h
    enr_dfs = pa.enrich_missing_pit_features(
        [
            comp["pack"]["d30_9"], comp["pack"]["d80_9"],
            pd.DataFrame(comp["o34_d"][0]), pd.DataFrame(comp["o34_d"][1]),
            pd.DataFrame(comp["o45_h"][0]), pd.DataFrame(comp["o45_h"][1]),
        ],
        prev_all, raw_pit["ice_3d_max"],
    )
    comp["pack"]["d30_9"], comp["pack"]["d80_9"] = enr_dfs[0], enr_dfs[1]
    comp["o34_d"] = (enr_dfs[2].to_dict("records"), enr_dfs[3].to_dict("records"))
    comp["o45_h"] = (enr_dfs[4].to_dict("records"), enr_dfs[5].to_dict("records"))
    cal_5y_all = sorted({str(d)[:10] for d in assets["ra_full"]["cal_5y"]} | set(assets["cal_full"]))
    abn12_fixed = pa.build_abn12_with_reset_fix(cal_5y_all)
    print(f"[Wave5B] Loaded all assets & reset-fixed s_abn12 in {time.time() - t0:.1f}s", flush=True)

    summary_rows, luck_rows = [], []

    # 1. Historical 4Y Forward-Mirror: 2021-01-04..2024-12-31 (and 2021-11-16..2024-12-31 9Strat parity)
    cfg_m0 = wb.cfg_zero()
    cfg_m2 = wb.cfg_full(s6_u5_abn12_p14=False, s7_u6_5ban_lt22t=False)
    cal_2124_full = [d for d in cal_all if "2021-01-04" <= d <= "2024-12-31"]
    cal_2124_9str = [d for d in cal_all if "2021-11-16" <= d <= "2024-12-31"]
    curves_2124: dict[str, dict[str, Any]] = {}

    for epoch_lbl, cal_use, lo_d in [
        ("Hist4Y_2101_2412", cal_2124_full, "2021-01-04"),
        ("Hist9S_2111_2412", cal_2124_9str, "2021-11-16"),
    ]:
        res_pair = {}
        for mname, cfg in [("M0_TRUE_LIVE_S43_9Strat", cfg_m0), ("M2_FINAL_S44_CLEAN_9Strat", cfg_m2)]:
            d30, pm, sp = _build_2124_df(comp, cfg, "030", lo_d)
            d80, _, _ = _build_2124_df(comp, cfg, "080", lo_d)
            rk = s2b.make_custom_rank_key(pm, "s4_default", sp)
            r30 = fe.run_daybyday_forward_mirror(assets, d30, rk, cal_use, prev_all, raw_pit["hs300_map"], "030", ice_3d_map=raw_pit["ice_3d_max"])
            r80 = fe.run_daybyday_forward_mirror(assets, d80, rk, cal_use, prev_all, raw_pit["hs300_map"], "080", ice_3d_map=raw_pit["ice_3d_max"])
            met = fe.calc_full_d15_metrics(r30["dr"], r80["dr"], r80["c300"], r80["tdf"], r80["cal"], lo_d, "2024-12-31")
            summary_rows.append({"epoch": epoch_lbl, "window": f"{lo_d}..2024-12-31", "model": mname, **met})
            res_pair[mname] = (d30, d80, pm, sp, r30, r80)
            if epoch_lbl == "Hist4Y_2101_2412":
                curves_2124[mname] = {"cal": r80["cal"], "dr30": r30["dr"], "dr80": r80["dr"], "tdf": r80["tdf"]}
        _, b80, _, _, _, rb80 = res_pair["M0_TRUE_LIVE_S43_9Strat"]
        vd30, vd80, vpm, vsp, _, rv80 = res_pair["M2_FINAL_S44_CLEAN_9Strat"]
        lk = _strip_luck_forward(assets, b80, rb80["tdf"], vd30, vd80, rv80["tdf"], vpm, vsp, cal_use, prev_all, raw_pit["hs300_map"], zdjk_fn, False, False, raw_pit["mkt_amt_t"])
        luck_rows.append({"epoch": epoch_lbl, "comparison": "M2_vs_M0", **lk})

    # 2. Live 2Y Forward-Mirror: 2025-02-13..2026-12-03 (S4.4 ZSXQ Live 441d) & 2025-01-02..2026-12-03 (Full 464d)
    cfg_m1 = wb.cfg_zero()
    cfg_m3 = wb.cfg_full(s6_u5_abn12_p14=False)
    cal_2526_live = [d for d in assets["cal_full"] if "2025-02-13" <= d <= "2026-12-03"]
    cal_2526_full = [d for d in cal_all if "2025-01-02" <= d <= "2026-12-03"]
    WINS_LIVE = [
        ("2025", "2025-02-13", "2025-12-31"),
        ("2026Q1", "2026-01-01", "2026-03-31"),
        ("2026Q2", "2026-04-01", "2026-06-30"),
        ("2026Q3", "2026-07-01", "2026-09-30"),
        ("2026Q4", "2026-10-01", "2026-12-03"),
        ("2026", "2026-01-01", "2026-12-03"),
        ("2Y", "2025-02-13", "2026-12-03"),
    ]
    curves_2526_live: dict[str, dict[str, Any]] = {}
    main_runs_live: dict[str, Any] = {}

    for mname, track, cfg, is_clean in [
        ("M0_TRUE_LIVE_S43_9Strat", "TrackA_9Strat", cfg_m0, False),
        ("M1_TRUE_LIVE_S43_Tier0SZ", "TrackB_Tier0_SZ", cfg_m1, False),
        ("M2_FINAL_S44_CLEAN_9Strat", "TrackA_9Strat", cfg_m2, True),
        ("M3_FINAL_S44_CLEAN_Tier0SZ", "TrackB_Tier0_SZ", cfg_m3, True),
    ]:
        d30, pm, sp = wb.build_step_dfs(comp, cfg, track, "030")
        d80, _, _ = wb.build_step_dfs(comp, cfg, track, "080")
        rk = s2b.make_custom_rank_key(pm, "s4_default", sp)
        u6_on = bool(is_clean and ("Tier0" in track))
        r30 = fe.run_daybyday_forward_mirror(
            assets, d30, rk, cal_2526_live, prev_all, raw_pit["hs300_map"], "030",
            zdjk_fn=zdjk_fn, apply_u1_zdjk=is_clean, apply_u6_5ban_amt=u6_on,
            mkt_amt_map=raw_pit["mkt_amt_t"], ice_3d_map=raw_pit["ice_3d_max"],
        )
        r80 = fe.run_daybyday_forward_mirror(
            assets, d80, rk, cal_2526_live, prev_all, raw_pit["hs300_map"], "080",
            zdjk_fn=zdjk_fn, apply_u1_zdjk=is_clean, apply_u6_5ban_amt=u6_on,
            mkt_amt_map=raw_pit["mkt_amt_t"], ice_3d_map=raw_pit["ice_3d_max"],
        )
        main_runs_live[mname] = (d30, d80, pm, sp, r30, r80)
        curves_2526_live[mname] = {"cal": r80["cal"], "dr30": r30["dr"], "dr80": r80["dr"], "tdf": r80["tdf"]}
        for wn, lo, hi in WINS_LIVE:
            met = fe.calc_full_d15_metrics(r30["dr"], r80["dr"], r80["c300"], r80["tdf"], r80["cal"], lo, hi)
            summary_rows.append({"epoch": "Live2Y_2502_2612", "window": wn, "model": mname, **met})

        # Also run full 2025-01-02..2026-12-03 calendar sensitivity (includes Jan-Feb 2025 10cm legacy)
        r30_f = fe.run_daybyday_forward_mirror(
            assets, d30, rk, cal_2526_full, prev_all, raw_pit["hs300_map"], "030",
            zdjk_fn=zdjk_fn, apply_u1_zdjk=is_clean, apply_u6_5ban_amt=u6_on,
            mkt_amt_map=raw_pit["mkt_amt_t"], ice_3d_map=raw_pit["ice_3d_max"],
        )
        r80_f = fe.run_daybyday_forward_mirror(
            assets, d80, rk, cal_2526_full, prev_all, raw_pit["hs300_map"], "080",
            zdjk_fn=zdjk_fn, apply_u1_zdjk=is_clean, apply_u6_5ban_amt=u6_on,
            mkt_amt_map=raw_pit["mkt_amt_t"], ice_3d_map=raw_pit["ice_3d_max"],
        )
        met_f = fe.calc_full_d15_metrics(r30_f["dr"], r80_f["dr"], r80_f["c300"], r80_f["tdf"], r80_f["cal"], "2025-01-02", "2026-12-03")
        summary_rows.append({"epoch": "Full2Y_2501_2612", "window": "2Y_Full464d", "model": mname, **met_f})
        if mname == "M3_FINAL_S44_CLEAN_Tier0SZ":
            main_runs_full_m3 = (r30_f, r80_f)
            curves_2526_live["M3_Full464d"] = {"cal": r80_f["cal"], "dr30": r30_f["dr"], "dr80": r80_f["dr"], "tdf": r80_f["tdf"]}

    # Luck stripping on Live2Y: M2 vs M0, M3 vs M1, M3 vs M0
    for lbl, b_nm, v_nm, u6f in [
        ("M2_vs_M0", "M0_TRUE_LIVE_S43_9Strat", "M2_FINAL_S44_CLEAN_9Strat", False),
        ("M3_vs_M1", "M1_TRUE_LIVE_S43_Tier0SZ", "M3_FINAL_S44_CLEAN_Tier0SZ", True),
        ("M3_vs_M0", "M0_TRUE_LIVE_S43_9Strat", "M3_FINAL_S44_CLEAN_Tier0SZ", True),
    ]:
        _, b80, _, _, _, rb80 = main_runs_live[b_nm]
        vd30, vd80, vpm, vsp, _, rv80 = main_runs_live[v_nm]
        lk = _strip_luck_forward(assets, b80, rb80["tdf"], vd30, vd80, rv80["tdf"], vpm, vsp, cal_2526_live, prev_all, raw_pit["hs300_map"], zdjk_fn, True, u6f, raw_pit["mkt_amt_t"])
        luck_rows.append({"epoch": "Live2Y_2502_2612", "comparison": lbl, **lk})

    # 3. M4 (+25% BuyFlat Cap100) with Wave 4B reset-fixed s_abn12 (both S3_Pure & S4_Pure; both DailyCap100 & PosLockCap100)
    _, _, _, _, rm30, rm80 = main_runs_live["M3_FINAL_S44_CLEAN_Tier0SZ"]
    for abn_lbl, abn_key in [("S3Pure", "s3_fixed"), ("S4Pure", "s4_fixed")]:
        sub30 = pd.concat([abn12_fixed[abn_key][0], comp["d4_oct"][0]], ignore_index=True)
        sub80 = pd.concat([abn12_fixed[abn_key][1], comp["d4_oct"][1]], ignore_index=True)
        m4 = fe.run_m4_buyflat_cap100(assets, rm30, rm80, sub30, sub80, cal_2526_live, prev_all, raw_pit["hs300_map"], zdjk_fn, w_s=0.25)

        # Solo sub-account metrics
        solo_met = fe.calc_full_d15_metrics(m4["sub_solo_30"]["dr"], m4["sub_solo_80"]["dr"], m4["sub_solo_80"]["c300"], m4["sub_solo_80"]["tdf"], m4["cal"], "2025-02-13", "2026-12-03")
        summary_rows.append({"epoch": "Live2Y_2502_2612", "window": "2Y", "model": f"SubSolo_{abn_lbl}_ResetFixed", **solo_met})

        for cap_lbl, d3_k, d8_k, td_k in [
            (f"M4_FINAL_S44_PLUS_25IDLE_{abn_lbl}_DailyCap100", "daily_30", "daily_80", "daily_tdf"),
            (f"M4_FINAL_S44_PLUS_25IDLE_{abn_lbl}_PosLockCap100", "poslock_30", "poslock_80", "poslock_tdf"),
            (f"M4_FINAL_S44_PLUS_25IDLE_{abn_lbl}_Strict0925_PosLockCap100", "strict0925_30", "strict0925_80", "strict0925_tdf"),
        ]:
            for wn, lo, hi in WINS_LIVE:
                met = fe.calc_full_d15_metrics(m4[d3_k], m4[d8_k], m4["c300"], m4[td_k], m4["cal"], lo, hi)
                summary_rows.append({"epoch": "Live2Y_2502_2612", "window": wn, "model": cap_lbl, **met})
            if abn_lbl == "S3Pure" and "DailyCap100" in cap_lbl:
                curves_2526_live["M4_DailyCap100"] = {"cal": m4["cal"], "dr30": m4[d3_k], "dr80": m4[d8_k], "tdf": m4[td_k]}
            if abn_lbl == "S3Pure" and "PosLockCap100" in cap_lbl and "Strict0925" not in cap_lbl:
                curves_2526_live["M4_PosLockCap100"] = {"cal": m4["cal"], "dr30": m4[d3_k], "dr80": m4[d8_k], "tdf": m4[td_k]}
                m4_pl_tdf = m4[td_k]
                m4_pl_nav = float(np.prod(1.0 + m4[d8_k]))
                m4_sub_taken = m4["sub_taken_80"]["tdf"]
            if abn_lbl == "S3Pure" and "Strict0925" in cap_lbl:
                curves_2526_live["M4_Strict0925_PosLock"] = {"cal": m4["cal"], "dr30": m4[d3_k], "dr80": m4[d8_k], "tdf": m4[td_k]}

    # Also run M4 on Full2Y_2501_2612 (464d) for S3Pure
    sub30_s3 = pd.concat([abn12_fixed["s3_fixed"][0], comp["d4_oct"][0]], ignore_index=True)
    sub80_s3 = pd.concat([abn12_fixed["s3_fixed"][1], comp["d4_oct"][1]], ignore_index=True)
    m4_full = fe.run_m4_buyflat_cap100(assets, main_runs_full_m3[0], main_runs_full_m3[1], sub30_s3, sub80_s3, cal_2526_full, prev_all, raw_pit["hs300_map"], zdjk_fn, w_s=0.25)
    for cl, d3k, d8k, tdk in [
        ("M4_FINAL_S44_PLUS_25IDLE_S3Pure_DailyCap100", "daily_30", "daily_80", "daily_tdf"),
        ("M4_FINAL_S44_PLUS_25IDLE_S3Pure_PosLockCap100", "poslock_30", "poslock_80", "poslock_tdf"),
        ("M4_FINAL_S44_PLUS_25IDLE_S3Pure_Strict0925_PosLockCap100", "strict0925_30", "strict0925_80", "strict0925_tdf"),
    ]:
        met_m4f = fe.calc_full_d15_metrics(m4_full[d3k], m4_full[d8k], m4_full["c300"], m4_full[tdk], m4_full["cal"], "2025-01-02", "2026-12-03")
        summary_rows.append({"epoch": "Full2Y_2501_2612", "window": "2Y_Full464d", "model": cl, **met_m4f})

    # 4. Yearly, Monthly, Strategy Attribution, Ledger, and Wave 5A 10-day Parity Check
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(CUR / "fm_summary_metrics.csv", index=False)
    pd.DataFrame(luck_rows).to_csv(CUR / "fm_luck_strip_audit.csv", index=False)

    y_df = rep.build_yearly_table(curves_2124, curves_2526_live, cal_all, prev_all, raw_pit["hs300_map"])
    y_df.to_csv(CUR / "fm_yearly_2021_2026.csv", index=False)

    m_df = rep.build_monthly_table_2526(curves_2526_live, cal_2526_full, prev_all, raw_pit["hs300_map"])
    m_df.to_csv(CUR / "fm_monthly_2025_2026.csv", index=False)

    m3_nav = float(np.prod(1.0 + rm80["dr"]))
    attr_df = rep.build_strategy_attribution({
        "M3_FINAL_S44_CLEAN_Tier0SZ": (rm80["tdf"], m3_nav),
        "M4_S3Pure_PosLockCap100": (m4_pl_tdf, m4_pl_nav),
    })
    attr_df.to_csv(CUR / "fm_strategy_attribution.csv", index=False)

    # Full S4.4 trade ledger (2021-01..2024-12 M2 + 2025-02..2026-12 M4_PosLock + M3)
    m2_2124_tdf = curves_2124["M2_FINAL_S44_CLEAN_9Strat"]["tdf"].assign(epoch="Hist4Y_21_24", model="M2_FINAL_S44_CLEAN", port_w=1.0)
    m3_2526_tdf = rm80["tdf"].assign(epoch="Live2Y_25_26", model="M3_FINAL_S44_CLEAN_Tier0SZ", port_w=1.0)
    m4_sub_tdf = m4_sub_taken.assign(epoch="Live2Y_25_26", model="M4_SubAccount_25Idle", port_w=0.25)
    lcols = ["epoch", "model", "buy_date", "buy_hhmm", "exit_date", "exit_hhmm", "sid", "tier", "code6", "name", "score", "net_ret", "port_w", "sig_date"]
    ledger = pd.concat([
        m2_2124_tdf[[c for c in lcols if c in m2_2124_tdf.columns]],
        m3_2526_tdf[[c for c in lcols if c in m3_2526_tdf.columns]],
        m4_sub_tdf[[c for c in lcols if c in m4_sub_tdf.columns]],
    ], ignore_index=True).sort_values(["buy_date", "model", "sid"], kind="mergesort")
    ledger.to_csv(CUR / "fm_trade_ledger_s44.csv", index=False)

    par_df = rep.check_wave5a_parity_10d(raw_pit, zd_df)
    par_df.to_csv(CUR / "fm_wave5a_parity_check.csv", index=False)

    print(f"[Wave5B DONE in {time.time() - t0:.1f}s]")
    print("\n=== SUMMARY (2Y / Hist4Y) ===")
    s_show = sum_df[sum_df["window"].isin(["2021-01-04..2024-12-31", "2021-11-16..2024-12-31", "2Y", "2Y_Full464d"])]
    print(s_show[["epoch", "window", "model", "n", "nav_80x", "nav_30x", "c300_x", "geo_ex300_x", "arith_ex300_x", "exTop3_x", "mdd%", "calmar", "sharpe", "sortino", "wr%", "plr", "big_loss_lt7%", "max_consec_loss", "max_uw_days"]].to_string(index=False))
    print("\n=== WAVE5A 10-DAY PARITY CHECK ===")
    print(par_df[["sig_date", "buy_date", "w5a_ice3d", "raw_ice3d", "ice_match", "w5a_amt_t", "raw_amt_t", "amt_match", "sw2_ge4_match", "w5a_zdjk_n", "zdjk_match"]].to_string(index=False))


if __name__ == "__main__":
    main()
