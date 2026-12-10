#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_stepwise_and_lofo.py — Requirement 1 (Stepwise S0..S7) + Requirement 2 (LOFO from FINAL_S44)."""
from __future__ import annotations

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

STEPWISE_SPECS: list[tuple[str, dict[str, bool]]] = [
    ("S0_TRUE_LIVE_S43", wb.cfg_zero()),
    ("S1_p_BUGFIX_20CM", wb.cfg_zero(s1_bugfix_20cm=True)),
    ("S2_p_U1_AbnA1to4", wb.cfg_zero(s1_bugfix_20cm=True, s2_u1_abn=True)),
    ("S3_p_U2_VetoL4Ice3", wb.cfg_zero(s1_bugfix_20cm=True, s2_u1_abn=True, s3_u2_vetol4=True)),
    ("S4_p_U3_W2A10cm", wb.cfg_zero(s1_bugfix_20cm=True, s2_u1_abn=True, s3_u2_vetol4=True, s4_u3_34_dt17=True, s4_u3_45_hq=True)),
    ("S5_p_U4_W2B20cm", wb.cfg_zero(s1_bugfix_20cm=True, s2_u1_abn=True, s3_u2_vetol4=True, s4_u3_34_dt17=True, s4_u3_45_hq=True, s5_u4_prio421=True, s5_u4_sw2=True, s5_u4_drop_l2_abear=True)),
    ("S6_p_U5_Abn12_P14", wb.cfg_zero(s1_bugfix_20cm=True, s2_u1_abn=True, s3_u2_vetol4=True, s4_u3_34_dt17=True, s4_u3_45_hq=True, s5_u4_prio421=True, s5_u4_sw2=True, s5_u4_drop_l2_abear=True, s6_u5_abn12_p14=True)),
    ("S7_With_S6_Full", wb.cfg_full()),
    ("S7b_FINAL_S44_CLEAN", wb.cfg_full(s6_u5_abn12_p14=False)),
]

LOFO_PRUNED_SPECS: list[tuple[str, dict[str, bool]]] = [
    ("00_FINAL_S44_CLEAN", wb.cfg_full(s6_u5_abn12_p14=False)),
    ("LOFO_m_S1_Bugfix20cm", wb.cfg_full(s6_u5_abn12_p14=False, s1_bugfix_20cm=False)),
    ("LOFO_m_S2_U1_AbnA1to4", wb.cfg_full(s6_u5_abn12_p14=False, s2_u1_abn=False)),
    ("LOFO_m_S3_U2_VetoL4Ice3", wb.cfg_full(s6_u5_abn12_p14=False, s3_u2_vetol4=False)),
    ("LOFO_m_S4_U3_W2A_Both", wb.cfg_full(s6_u5_abn12_p14=False, s4_u3_34_dt17=False, s4_u3_45_hq=False)),
    ("LOFO_m_S4a_3to4_DropT17", wb.cfg_full(s6_u5_abn12_p14=False, s4_u3_34_dt17=False)),
    ("LOFO_m_S4b_4to5_HalfQ", wb.cfg_full(s6_u5_abn12_p14=False, s4_u3_45_hq=False)),
    ("LOFO_m_S5_U4_W2B_All3", wb.cfg_full(s6_u5_abn12_p14=False, s5_u4_prio421=False, s5_u4_sw2=False, s5_u4_drop_l2_abear=False)),
    ("LOFO_m_S5a_Prio421", wb.cfg_full(s6_u5_abn12_p14=False, s5_u4_prio421=False)),
    ("LOFO_m_S5b_sw2ge4_L1L4", wb.cfg_full(s6_u5_abn12_p14=False, s5_u4_sw2=False)),
    ("LOFO_m_S5c_DropL2Abear", wb.cfg_full(s6_u5_abn12_p14=False, s5_u4_drop_l2_abear=False)),
    ("LOFO_m_S7_U6_5banLt22T", wb.cfg_full(s6_u5_abn12_p14=False, s7_u6_5ban_lt22t=False)),
]

LOFO_SPECS: list[tuple[str, dict[str, bool]]] = [
    ("00_FINAL_S44", wb.cfg_full()),
    ("LOFO_m_S1_Bugfix20cm", wb.cfg_full(s1_bugfix_20cm=False)),
    ("LOFO_m_S2_U1_AbnA1to4", wb.cfg_full(s2_u1_abn=False)),
    ("LOFO_m_S3_U2_VetoL4Ice3", wb.cfg_full(s3_u2_vetol4=False)),
    ("LOFO_m_S4_U3_W2A_Both", wb.cfg_full(s4_u3_34_dt17=False, s4_u3_45_hq=False)),
    ("LOFO_m_S4a_3to4_DropT17", wb.cfg_full(s4_u3_34_dt17=False)),
    ("LOFO_m_S4b_4to5_HalfQ", wb.cfg_full(s4_u3_45_hq=False)),
    ("LOFO_m_S5_U4_W2B_All3", wb.cfg_full(s5_u4_prio421=False, s5_u4_sw2=False, s5_u4_drop_l2_abear=False)),
    ("LOFO_m_S5a_Prio421", wb.cfg_full(s5_u4_prio421=False)),
    ("LOFO_m_S5b_sw2ge4_L1L4", wb.cfg_full(s5_u4_sw2=False)),
    ("LOFO_m_S5c_DropL2Abear", wb.cfg_full(s5_u4_drop_l2_abear=False)),
    ("LOFO_m_S6_U5_Abn12_P14", wb.cfg_full(s6_u5_abn12_p14=False)),
    ("LOFO_m_S7_U6_5banLt22T", wb.cfg_full(s7_u6_5ban_lt22t=False)),
]


def _run_cfg(comp: dict[str, Any], cfg: dict[str, bool], track: str, lo: str, hi: str, raw_w2a: bool = False) -> tuple[dict, dict, pd.DataFrame, pd.DataFrame, dict, dict | None]:
    d30, pmap, sub_p = wb.build_step_dfs(comp, cfg, track, "030", use_raw_w2a=raw_w2a)
    d80, _, _ = wb.build_step_dfs(comp, cfg, track, "080", use_raw_w2a=raw_w2a)
    r30, r80, _ = ws.run_slot1_curve(comp, d30, d80, pmap, sub_p, lo, hi)
    return r30, r80, d30, d80, pmap, sub_p


def main() -> None:
    t0 = time.time()
    comp = wb.load_w4a_bundle()
    assets = comp["assets"]
    print(f"[W4A Step1] Loaded bundle in {time.time() - t0:.1f}s", flush=True)

    step_rows, hist_rows, lofo_rows, lofo_diffs = [], [], [], []

    # 1) Stepwise S0..S7 on Track A, Track B, Track B FY26
    for track in ("TrackA_9Strat", "TrackB_Tier0_SZ", "TrackB_FY26_NoJulyLock"):
        prev_tdf = None
        for tag, cfg in STEPWISE_SPECS:
            if "FY26" in track and tag not in ("S0_TRUE_LIVE_S43", "S6_p_U5_Abn12_P14", "S7_With_S6_Full", "S7b_FINAL_S44_CLEAN"):
                continue
            r30, r80, d30, d80, pmap, sub_p = _run_cfg(comp, cfg, track, "2025-01-02", "2026-12-03")
            extra: dict[str, Any] = {}
            if prev_tdf is not None:
                pk = {(r.buy_date, r.sid, r.code6) for r in prev_tdf.itertuples(index=False)}
                ck = {(r.buy_date, r.sid, r.code6) for r in r80["tdf"].itertuples(index=False)}
                extra["step_drop_n"], extra["step_add_n"] = len(pk - ck), len(ck - pk)
            else:
                extra["step_drop_n"], extra["step_add_n"] = 0, 0
            step_rows.append(ws.eval_d15_full(r30, r80, track, tag, ws.WINS_2526, extra))
            prev_tdf = r80["tdf"]
        if track in ("TrackA_9Strat", "TrackB_Tier0_SZ"):
            r30, r80, _, _, _, _ = _run_cfg(comp, STEPWISE_SPECS[4][1], track, "2025-01-02", "2026-12-03", raw_w2a=True)
            step_rows.append(ws.eval_d15_full(r30, r80, track, "REF_S4_RAW_W2A_WithPe34Ut", ws.WINS_2526, {"step_drop_n": -1, "step_add_n": -1}))

    # 2) Historical 2021-2024 Stepwise & LOFO
    wins_21 = [("21_24", "2021-11-16", "2024-12-31")]
    for tag, cfg in STEPWISE_SPECS[:8]:
        if tag == "S7_With_S6_Full":
            continue
        r30, r80, _, _, _, _ = _run_cfg(comp, cfg, "Hist_21_24_9Strat", "2021-11-16", "2024-12-31")
        hist_rows.append(ws.eval_d15_full(r30, r80, "Hist_21_24_Stepwise", tag, wins_21))

    # 3) LOFO Final Audit from FINAL_S44
    for track in ("TrackA_9Strat", "TrackB_Tier0_SZ", "TrackB_FY26_NoJulyLock"):
        base_pack = None
        for tag, cfg in LOFO_SPECS:
            if track == "TrackA_9Strat" and tag == "LOFO_m_S7_U6_5banLt22T":
                continue
            if "FY26" in track and tag not in ("00_FINAL_S44", "LOFO_m_S7_U6_5banLt22T"):
                continue
            r30, r80, d30, d80, pmap, sub_p = _run_cfg(comp, cfg, track, "2025-01-02", "2026-12-03")
            extra: dict[str, Any] = {}
            if tag == "00_FINAL_S44":
                base_pack = (d30, d80, r80["tdf"], pmap, sub_p)
            elif base_pack is not None:
                fd30, fd80, ftdf, fpm, fsp = base_pack
                df_d, st = ws.classify_and_strip_diffs(assets, d80, r80["tdf"], fd30, fd80, ftdf, fpm, fsp, "2025-01-02", "2026-12-03")
                extra.update({
                    "final_drops_vs_lofo": st["drop_n"], "final_adds_vs_lofo": st["add_n"],
                    "cascade_bridge_n": st["cascade_bridge_n"],
                    "final_stripTop1_2Y": st["stripTop1_resim80x"],
                    "final_stripCascade_2Y": st["stripCascade_resim80x"],
                    "final_stripAllNonSameDt_2Y": st["stripAllNonSameDt_resim80x"],
                })
                if not df_d.empty:
                    df_d.insert(0, "scheme", tag)
                    df_d.insert(0, "track", track)
                    lofo_diffs.append(df_d)
            lofo_rows.append(ws.eval_d15_full(r30, r80, track, tag, ws.WINS_2526, extra))

    for tag, cfg in LOFO_SPECS[:-1]:
        r30, r80, _, _, _, _ = _run_cfg(comp, cfg, "Hist_21_24_9Strat", "2021-11-16", "2024-12-31")
        hist_rows.append(ws.eval_d15_full(r30, r80, "Hist_21_24_LOFO", tag, wins_21))

    # 4) LOFO Audit from Pruned FINAL_S44_CLEAN (without s_abn12 P=14 in Main) + Rejected-L1 AddBack check
    lofo_p_rows, lofo_p_diffs, lofo_p_hist = [], [], []
    for track in ("TrackA_9Strat", "TrackB_Tier0_SZ", "TrackB_FY26_NoJulyLock"):
        bp_pack = None
        for tag, cfg in LOFO_PRUNED_SPECS:
            if track == "TrackA_9Strat" and tag == "LOFO_m_S7_U6_5banLt22T":
                continue
            if "FY26" in track and tag not in ("00_FINAL_S44_CLEAN", "LOFO_m_S7_U6_5banLt22T"):
                continue
            r30, r80, d30, d80, pmap, sub_p = _run_cfg(comp, cfg, track, "2025-01-02", "2026-12-03")
            extra: dict[str, Any] = {}
            if tag == "00_FINAL_S44_CLEAN":
                bp_pack = (d30, d80, r80["tdf"], pmap, sub_p)
            elif bp_pack is not None:
                fd30, fd80, ftdf, fpm, fsp = bp_pack
                df_d, st = ws.classify_and_strip_diffs(assets, d80, r80["tdf"], fd30, fd80, ftdf, fpm, fsp, "2025-01-02", "2026-12-03")
                extra.update({
                    "final_drops_vs_lofo": st["drop_n"], "final_adds_vs_lofo": st["add_n"],
                    "cascade_bridge_n": st["cascade_bridge_n"],
                    "final_stripTop1_2Y": st["stripTop1_resim80x"],
                    "final_stripCascade_2Y": st["stripCascade_resim80x"],
                    "final_stripAllNonSameDt_2Y": st["stripAllNonSameDt_resim80x"],
                })
                if not df_d.empty:
                    df_d.insert(0, "scheme", tag); df_d.insert(0, "track", track)
                    lofo_p_diffs.append(df_d)
            lofo_p_rows.append(ws.eval_d15_full(r30, r80, track, tag, ws.WINS_2526, extra))
        if "FY26" not in track and bp_pack is not None:
            fd30, fd80, ftdf, fpm, fsp = bp_pack
            for rtag, ov in [
                ("CHECK_AddBack_L1_688_-4", {"chk_l1_688": True}),
                ("CHECK_AddBack_L1_W2DT_-6", {"chk_l1_w2dt": True}),
                ("CHECK_AddBack_L1_A2_ALL", {"chk_l1_a2": True}),
            ]:
                xr30, xr80, xd30, xd80, _, _ = _run_cfg(comp, wb.cfg_full(s6_u5_abn12_p14=False, **ov), track, "2025-01-02", "2026-12-03")
                df_d, st = ws.classify_and_strip_diffs(assets, xd80, xr80["tdf"], fd30, fd80, ftdf, fpm, fsp, "2025-01-02", "2026-12-03")
                lofo_p_rows.append(ws.eval_d15_full(xr30, xr80, track, rtag, ws.WINS_2526, {
                    "final_drops_vs_lofo": st["drop_n"], "final_adds_vs_lofo": st["add_n"],
                    "cascade_bridge_n": st["cascade_bridge_n"],
                }))
    for tag, cfg in LOFO_PRUNED_SPECS[:-1]:
        r30, r80, _, _, _, _ = _run_cfg(comp, cfg, "Hist_21_24_9Strat", "2021-11-16", "2024-12-31")
        lofo_p_hist.append(ws.eval_d15_full(r30, r80, "Hist_21_24_LOFO_CLEAN", tag, wins_21))
    pd.DataFrame(lofo_p_rows).to_csv(CUR / "lofo_pruned_audit.csv", index=False)
    pd.DataFrame(lofo_p_hist).to_csv(CUR / "hist_21_24_lofo_pruned.csv", index=False)
    if lofo_p_diffs:
        pd.concat(lofo_p_diffs, ignore_index=True).to_csv(CUR / "lofo_pruned_trade_diffs.csv", index=False)

    pd.DataFrame(step_rows).to_csv(CUR / "stepwise_cumulation.csv", index=False)
    pd.DataFrame(hist_rows).to_csv(CUR / "hist_21_24_stepwise_lofo.csv", index=False)
    pd.DataFrame(lofo_rows).to_csv(CUR / "lofo_final_audit.csv", index=False)
    if lofo_diffs:
        pd.concat(lofo_diffs, ignore_index=True).to_csv(CUR / "lofo_trade_diffs.csv", index=False)

    print(f"[W4A Step1 DONE in {time.time() - t0:.1f}s]")
    sdf = pd.DataFrame(step_rows)
    pcols = ["track", "scheme", "step_drop_n", "step_add_n", "25_80x", "26H1_80x", "26Q3_80x", "26Q4_80x", "26_80x", "2Y_80x", "2Y_30x", "2Y_ex300x", "2Y_ex3x", "2Y_mdd", "2Y_cal", "2Y_wr"]
    print("\n=== STEPWISE CUMULATION ===")
    print(sdf[pcols].to_string(index=False))
    print("\n=== 2021-2024 STEPWISE & LOFO ===")
    print(pd.DataFrame(hist_rows)[["track", "scheme", "21_24_n", "21_24_80x", "21_24_30x", "21_24_ex300x", "21_24_ex3x", "21_24_mdd", "21_24_cal", "21_24_wr"]].to_string(index=False))
    print("\n=== LOFO FINAL AUDIT ===")
    lcols = ["track", "scheme", "25_80x", "26_80x", "2Y_80x", "2Y_30x", "2Y_mdd", "2Y_cal", "final_drops_vs_lofo", "final_adds_vs_lofo", "cascade_bridge_n", "final_stripCascade_2Y", "final_stripAllNonSameDt_2Y"]
    print(pd.DataFrame(lofo_rows)[[c for c in lcols if c in pd.DataFrame(lofo_rows).columns]].to_string(index=False))


if __name__ == "__main__":
    main()
