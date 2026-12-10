#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_luck_monthly_and_arch.py — Req 3 (Chain-Luck + Monthly NAV) + Req 4 (1-Slot vs 2-Slot vs Sub-Account)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _w4a_builder as wb  # noqa: E402
import _w4a_sim as ws  # noqa: E402
import _wave1c_lib as w1c  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402


def _eval_weighted_curve(
    dr30: np.ndarray, dr80: np.ndarray, c300: np.ndarray, cal: np.ndarray,
    tdf_w: pd.DataFrame, track: str, arch: str, extra: dict[str, Any],
    sepa_pack: tuple[dict, dict, float, float] | None = None,
) -> dict[str, Any]:
    r30 = {"dr": dr30, "c300": c300, "tdf": tdf_w, "cal": cal}
    r80 = {"dr": dr80, "c300": c300, "tdf": tdf_w, "cal": cal}
    row = ws.eval_d15_full(r30, r80, track, arch, ws.WINS_2526, extra)
    for wn, lo, hi in ws.WINS_2526:
        if sepa_pack is not None:
            rm80, rs80, wm, ws_w = sepa_pack
            mm = w1c.calc_nav_metrics(rm80["dr"], rm80["c300"], rm80["tdf"], rm80["cal"], lo, hi)
            sm = w1c.calc_nav_metrics(rs80["dr"], rs80["c300"], rs80["tdf"], rs80["cal"], lo, hi)
            row[f"{wn}_ex3x"] = round((wm * mm["ex3_x"] + ws_w * sm["nav_x"]) / (wm + ws_w), 2)
        elif not tdf_w.empty and "port_w" in tdf_w.columns:
            ts = tdf_w[(tdf_w["buy_date"] >= lo) & (tdf_w["buy_date"] <= hi)]
            eff = np.sort(ts["net_ret"].to_numpy(float) * ts["port_w"].to_numpy(float))
            denom = float(np.prod(1.0 + eff[-3:])) if len(eff) > 3 else (float(np.prod(1.0 + eff)) if len(eff) else 1.0)
            row[f"{wn}_ex3x"] = round(float(row[f"{wn}_80x"]) / max(denom, 1e-6), 2) if len(eff) > 3 else 1.0
    return row


def _combine_independent_accounts(
    r_m30: dict, r_m80: dict, r_s30: dict, r_s80: dict, w_m: float, w_s: float,
    rebal_daily: bool, norm_peak: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    denom = (w_m + w_s) if norm_peak else 1.0
    if rebal_daily:
        return (
            (w_m * r_m30["dr"] + w_s * r_s30["dr"]) / denom,
            (w_m * r_m80["dr"] + w_s * r_s80["dr"]) / denom,
        )
    out = []
    for rm, rs in ((r_m30, r_s30), (r_m80, r_s80)):
        nm = np.cumprod(1.0 + rm["dr"])
        ns = np.cumprod(1.0 + rs["dr"])
        eq = (w_m * nm + w_s * ns) / denom
        dr = np.empty_like(eq)
        dr[0] = eq[0] - (w_m + w_s) / denom
        if not norm_peak:
            dr[0] = eq[0] / (w_m + w_s) - 1.0
        dr[1:] = eq[1:] / np.maximum(eq[:-1], 1e-12) - 1.0
        out.append(dr)
    return out[0], out[1]


def _idle_only_sleeve(
    comp: dict[str, Any],
    r_m30: dict, r_m80: dict,
    sub30: pd.DataFrame, sub80: pd.DataFrame, sub_pm: dict[str, float],
    lo: str, hi: str, w_s: float, mode: str,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Strict PIT idle-only sub-account re-simulation without truncating overnight holds mid-trade."""
    cal = list(r_m80["cal"])
    d2i = {d: i for i, d in enumerate(cal)}
    m_busy = np.zeros(len(cal), dtype=bool)
    for r in r_m80["tdf"].itertuples(index=False):
        i0, i1 = d2i.get(r.buy_date, -1), d2i.get(r.exit_date, -1)
        if i0 >= 0:
            end = i1 if int(r.exit_hhmm) > 925 else max(i0, i1 - 1)
            m_busy[i0 : end + 1] = True

    _, rs_all, _ = ws.run_slot1_curve(comp, sub30, sub80, sub_pm, None, lo, hi)
    kset = set()
    for r in rs_all["tdf"].itertuples(index=False):
        i0, i1 = d2i[r.buy_date], d2i[r.exit_date]
        if mode == "full_flat":
            ok = not m_busy[i0 : i1 + 1].any()
        else:
            ok = not m_busy[i0]
        if ok:
            kset.add((r.buy_date, r.code6))
    if not kset:
        return r_m30["dr"], r_m80["dr"], r_m80["tdf"]
    m3 = pd.Series(list(zip(sub30["buy_date"].astype(str), sub30["code6"].astype(str)))).isin(kset).to_numpy(bool)
    m8 = pd.Series(list(zip(sub80["buy_date"].astype(str), sub80["code6"].astype(str)))).isin(kset).to_numpy(bool)
    rf30, rf80, _ = ws.run_slot1_curve(comp, sub30[m3], sub80[m8], sub_pm, None, lo, hi)
    m_sub = np.zeros(len(cal), dtype=bool)
    for r in rf80["tdf"].itertuples(index=False):
        m_sub[d2i[r.buy_date] : d2i[r.exit_date] + 1] = True
    t_all = pd.concat([r_m80["tdf"], rf80["tdf"]], ignore_index=True)
    if mode == "buy_flat_cap100":
        ov = m_sub & m_busy
        return (
            np.where(ov, (1.0 - w_s) * r_m30["dr"] + w_s * rf30["dr"], r_m30["dr"] + w_s * rf30["dr"]),
            np.where(ov, (1.0 - w_s) * r_m80["dr"] + w_s * rf80["dr"], r_m80["dr"] + w_s * rf80["dr"]),
            t_all,
        )
    return r_m30["dr"] + w_s * rf30["dr"], r_m80["dr"] + w_s * rf80["dr"], t_all


def main() -> None:
    t0 = time.time()
    comp = wb.load_w4a_bundle()
    assets = comp["assets"]

    # Req 3: S0 vs FINAL_S44 trade diffs, chain-luck stripping & monthly NAV
    diff_dfs, luck_rows, month_dfs, arch_rows = [], [], [], []
    for track, v_with6, v_clean, lo, hi in [
        ("TrackA_9Strat", wb.cfg_full(s7_u6_5ban_lt22t=False), wb.cfg_full(s6_u5_abn12_p14=False, s7_u6_5ban_lt22t=False), "2025-01-02", "2026-12-03"),
        ("TrackB_Tier0_SZ", wb.cfg_full(), wb.cfg_full(s6_u5_abn12_p14=False), "2025-01-02", "2026-12-03"),
        ("Hist_21_24_9Strat", wb.cfg_full(s7_u6_5ban_lt22t=False), wb.cfg_full(s6_u5_abn12_p14=False, s7_u6_5ban_lt22t=False), "2021-11-16", "2024-12-31"),
    ]:
        b80_df, b_pm, b_sp = wb.build_step_dfs(comp, wb.cfg_zero(), track, "080")
        b30_df, _, _ = wb.build_step_dfs(comp, wb.cfg_zero(), track, "030")
        rb30, rb80, _ = ws.run_slot1_curve(comp, b30_df, b80_df, b_pm, b_sp, lo, hi)
        b_nav = w1c.calc_nav_metrics(rb80["dr"], rb80["c300"], rb80["tdf"], rb80["cal"], lo, hi)["nav_x"]

        res_variants = {}
        for vtag, final_cfg in [("FINAL_S44_CLEAN", v_clean), ("S7_With_S6", v_with6)]:
            f30_df, f_pm, f_sp = wb.build_step_dfs(comp, final_cfg, track, "030")
            f80_df, _, _ = wb.build_step_dfs(comp, final_cfg, track, "080")
            rf30, rf80, _ = ws.run_slot1_curve(comp, f30_df, f80_df, f_pm, f_sp, lo, hi)
            res_variants[vtag] = (f30_df, f80_df, f_pm, f_sp, rf30, rf80)

            df_d, st = ws.classify_and_strip_diffs(assets, b80_df, rb80["tdf"], f30_df, f80_df, rf80["tdf"], f_pm, f_sp, lo, hi)
            if not df_d.empty:
                df_d.insert(0, "variant", vtag)
                df_d.insert(0, "track", track)
                diff_dfs.append(df_d)
            f_nav30 = w1c.calc_nav_metrics(rf30["dr"], rf30["c300"], rf30["tdf"], rf30["cal"], lo, hi)["nav_x"]
            luck_rows.append({"track": track, "variant": vtag, "s0_nav80x": b_nav, "final_nav30x": f_nav30, **st})

        if lo == "2025-01-02":
            _, _, _, _, rmn30, rmn80 = res_variants["FINAL_S44_CLEAN"]
            _, _, _, _, rf30, rf80 = res_variants["S7_With_S6"]
            mdf = ws.calc_monthly_nav(rb80, rmn80)
            mdf_s7 = ws.calc_monthly_nav(rb80, rf80)
            mdf["s7_n"] = mdf_s7["final_n"]
            mdf["s7_m%"] = mdf_s7["final_m%"]
            mdf["s7_cum_x"] = mdf_s7["final_cum_x"]
            mdf.insert(0, "track", track)
            month_dfs.append(mdf)

            # Req 4: Capital Architectures (1-Slot vs 2-Slot 50/50 vs Sub-account)
            f30_c, f80_c, fpm_c, fsp_c, _, _ = res_variants["FINAL_S44_CLEAN"]
            f30_s7, f80_s7, fpm_s7, fsp_s7, _, _ = res_variants["S7_With_S6"]
            arch_rows.append(ws.eval_d15_full(rmn30, rmn80, track, "01a_1Slot_100pct_FINAL_CLEAN", ws.WINS_2526, {"peak_cap": 1.00}))
            arch_rows.append(ws.eval_d15_full(rf30, rf80, track, "01b_1Slot_100pct_S7_WithS6", ws.WINS_2526, {"peak_cap": 1.00}))

            s2_c = ws.run_2slot_50_50_sim(assets, f30_c, f80_c, fpm_c, fsp_c, lo, hi)
            s2_s7 = ws.run_2slot_50_50_sim(assets, f30_s7, f80_s7, fpm_s7, fsp_s7, lo, hi)
            for s2p, mtag, aname in [
                (s2_c, "rebal", "02a_2Slot_50_50_Rebal_CLEAN"), (s2_c, "cashpool", "02b_2Slot_50_50_CashPool_CLEAN"),
                (s2_s7, "rebal", "02c_2Slot_50_50_Rebal_WithS6"), (s2_s7, "cashpool", "02d_2Slot_50_50_CashPool_WithS6"),
            ]:
                r2_30, r2_80 = s2p[mtag]
                t2 = r2_80["tdf"].assign(port_w=0.50)
                arch_rows.append(_eval_weighted_curve(r2_30["dr"], r2_80["dr"], r2_80["c300"], r2_80["cal"], t2, track, aname, {"peak_cap": 1.00}))

            # Sub-account: s_abn12(S3_Pure) + s_duli_4b(10.15+)
            sub30 = pd.concat([comp["abn_s3"][0], comp["d4_oct"][0]], ignore_index=True)
            sub80 = pd.concat([comp["abn_s3"][1], comp["d4_oct"][1]], ignore_index=True)
            sub_pm = {"s_abn12": 1.0, "s_duli_4b": 2.0}
            rs30, rs80, _ = ws.run_slot1_curve(comp, sub30, sub80, sub_pm, None, lo, hi)
            if track == "TrackA_9Strat":
                arch_rows.append(ws.eval_d15_full(rs30, rs80, "SubAccount_Solo", "00_Sub_S3Pure_p_Duli4b_100pct", ws.WINS_2526, {"peak_cap": 1.00}))

            for m_lbl, rm30, rm80 in [("CLEAN_NoP14", rmn30, rmn80), ("S7_KeepP14", rf30, rf80)]:
                for wm, ws_w, reb, npk, nm in [
                    (0.80, 0.20, False, True, f"03a_80_20_SepAcct_{m_lbl}"),
                    (0.80, 0.20, True, True, f"03b_80_20_RebalDaily_{m_lbl}"),
                    (0.75, 0.25, False, True, f"03c_75_25_SepAcct_{m_lbl}"),
                    (0.75, 0.25, True, True, f"03d_75_25_RebalDaily_{m_lbl}"),
                    (1.00, 0.25, False, True, f"03e_100p25_SepAcct_Norm125_{m_lbl}"),
                    (1.00, 0.25, True, False, f"03f_100p25_Rebal_Overlay_{m_lbl}"),
                ]:
                    d30c, d80c = _combine_independent_accounts(rm30, rm80, rs30, rs80, wm, ws_w, reb, npk)
                    den = (wm + ws_w) if npk else 1.0
                    tw = pd.concat([rm80["tdf"].assign(port_w=wm / den), rs80["tdf"].assign(port_w=ws_w / den)], ignore_index=True)
                    sp = (rm80, rs80, wm, ws_w) if not reb else None
                    arch_rows.append(_eval_weighted_curve(d30c, d80c, rm80["c300"], rm80["cal"], tw, track, nm, {"peak_cap": round(wm + ws_w, 2)}, sepa_pack=sp))
                for imode, nm, pkc in [
                    ("buy_flat_cap100", f"03g_100Main_p_25BuyFlat_Cap100_{m_lbl}", 1.00),
                    ("buy_flat_overlay", f"03h_100Main_p_25BuyFlat_Overlay_{m_lbl}", 1.25),
                    ("full_flat", f"03i_100Main_p_25FullFlat_Cap100_{m_lbl}", 1.00),
                ]:
                    d30i, d80i, ti = _idle_only_sleeve(comp, rm30, rm80, sub30, sub80, sub_pm, lo, hi, 0.25, imode)
                    n_m = len(rm80["tdf"])
                    tw_i = ti.copy()
                    tw_i["port_w"] = np.where(np.arange(len(ti)) < n_m, 1.0, 0.25)
                    arch_rows.append(_eval_weighted_curve(d30i, d80i, rm80["c300"], rm80["cal"], tw_i, track, nm, {"peak_cap": pkc}))

    pd.concat(diff_dfs, ignore_index=True).to_csv(CUR / "trade_diffs_s0_vs_final.csv", index=False)
    pd.DataFrame(luck_rows).to_csv(CUR / "chain_luck_summary.csv", index=False)
    pd.concat(month_dfs, ignore_index=True).to_csv(CUR / "monthly_nav_2025_2026.csv", index=False)
    pd.DataFrame(arch_rows).to_csv(CUR / "capital_architecture_comparison.csv", index=False)

    # Export FINAL_S44_SPEC.json for Wave 5
    spec = {
        "spec_name": "FINAL_S44_CLEAN",
        "generated_date": "2026-12-09",
        "baseline_anchor": "TRUE_LIVE_S43",
        "bugfixes": ["fast_20cm_ranglu_today._load_kpl_recent: s[0] if isinstance(s,(list,tuple)) else s",
                     "fast_20cm_ranglu_today._load_zsxq_context: read KPL_THEME from zsxq_industry_ts_pit.parquet",
                     "3to4_suspension_zero_fix: handle trading halt without 0.0 close (-100% bug, e.g. 603030)"],
        "rules_included": [
            {"id": "U1", "scope": "OFFENSIVE_10", "rule": "zdjk_active==1 | reg_letter_10d>0 | space_10d100_t1<=0.0 | space_30d200_t1<=15.0"},
            {"id": "U2", "scope": "s_20cm_l4_v11", "rule": "mkt_ice_3d_max >= 3 -> VETO L4"},
            {"id": "U3a", "scope": "s_3to4", "rule": "drop f_T17_to_out (-10pt), keep f_T08_to_gold (+3pt)"},
            {"id": "U3b", "scope": "s_4to5", "rule": "drop f45_lhb_lh3 & f45_left_obc_turn, halve f45_lhb_quant_sell (-5 -> -2.5)"},
            {"id": "U4a", "scope": "s_20cm", "rule": "explicit leg priority L4 > L2 > L1 (P421)"},
            {"id": "U4b", "scope": "s_20cm_l1 & s_20cm_l4", "rule": "sw2_max_stk >= 4 -> VETO"},
            {"id": "U4c", "scope": "s_20cm_l2_inst", "rule": "delete A_bear (w_us_bear=0.0)"},
            {"id": "U6", "scope": "s_5ban (Tier0 SZ)", "rule": "mkt_t < 2.2T guardrail + 2026.07+ switch + consecutive loss circuit breaker"},
        ],
        "sub_account_architecture": {
            "recommended_split": "100% Main (FINAL_S44_CLEAN) + 25% BuyFlat/Independent Sub-Account",
            "sub_account_strategies": ["s_abn12 (S3_Pure, ZTRide93)", "s_duli_4b (2026-10-15+ switch, ZTRide)"],
            "lofo_reason_u5_moved_to_sub": "Under TRUE_LIVE_S43 + BUGFIX_20CM, keeping s_abn12(S4_Pure) P=14 in 100% Main buys 2025-09-03 吉视传媒 (-9.67%) which widens MDD (-24.02% -> -29.05%) and blocks 2025-09-04 L2 科新机电 (+4.20%, unlocked by U4c), dragging 2Y NAV down (TrackB 92,951.44x -> 90,623.37x, Calmar 2,212.82 -> 1,804.63). Moving s_abn12 strictly to the 25% Sub-Account captures 31 trades (7.37x 2Y, 10.26x 5Y S3_Pure) without hurting Main.",
        },
        "rules_explicitly_rejected": [
            "s_abn12 P=14.0 inside 100% Main (LOFO-pruned -> moved to Sub-Account; 21-24 +34.9% but 25-26 negative & blocks U4c)",
            "L1 restore A2_ALL", "L1 688 -4pt", "L1 W2DT -6pt", "FirstOrd +4pt",
            "L4 B2_clean agri/seed exemption", "ZTRide93/13:45 early sell on existing 6 strategies",
            "s_abn12 P=2.0/5.5 preemption", "s_duli_4b inside Tier0 main slot",
            "H1-H6, H9-H11 eliminated hypotheses",
        ],
    }
    (CUR / "FINAL_S44_SPEC.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[W4A Step2 DONE in {time.time() - t0:.1f}s]")
    print("\n=== CHAIN LUCK STRIP SUMMARY ===")
    print(pd.DataFrame(luck_rows).to_string(index=False))
    print("\n=== CAPITAL ARCHITECTURE (80bps) ===")
    acols = ["track", "scheme", "peak_cap", "25_80x", "26_80x", "2Y_80x", "2Y_30x", "2Y_ex300x", "2Y_ex3x", "2Y_mdd", "2Y_cal", "2Y_wr"]
    print(pd.DataFrame(arch_rows)[acols].to_string(index=False))


if __name__ == "__main__":
    main()
