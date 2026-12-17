#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_full_2y_5y_showdown.py — Scenario 6 Ultimate 2Y (472d) & 5Y-Permanent (1,232d) Matrix + Top-5 Extreme Audit."""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _saa_data_lib as lib
import _saa_sim_engine as eng

OUT = lib.OUT_DIR

OPEN_ALLOW_M4 = (set(lib.S61_PRIO.keys()) | {"s_abn12"}) - {"s_1to2", "s_fangong"}
BO_LINKED_10 = {"s_3to4": "linked_10", "s_high": "linked_10", "s_1to2": "linked_10"}

M4_POLICY_2Y: dict[str, Any] = {
    "allow_open_sids": OPEN_ALLOW_M4,
    "protect_mode": "prev_zt",
    "strong_override_sids": set(),
    "bo_rule_by_sid": BO_LINKED_10,
    "use_d4b_traffic_light": True,
    "use_d4b_morning_gate": True,
    "use_d4b_1454_swap": True,
}
M4_POLICY_5Y_PERM: dict[str, Any] = {
    "allow_open_sids": OPEN_ALLOW_M4,
    "protect_mode": "prev_zt",
    "strong_override_sids": set(),
    "bo_rule_by_sid": BO_LINKED_10,
    "use_d4b_traffic_light": False,
    "use_d4b_morning_gate": False,
    "use_d4b_1454_swap": False,
}
M4_D12_PROT_ABL: dict[str, Any] = {
    "allow_open_sids": OPEN_ALLOW_M4,
    "protect_mode": "strong_fresh",
    "strong_override_sids": {"s_5ban", "s_duli_kayidong", "s_3to4", "s_2to3", "s_4to5"},
    "bo_rule_by_sid": BO_LINKED_10,
    "use_d4b_traffic_light": True,
    "use_d4b_morning_gate": True,
    "use_d4b_1454_swap": True,
}


def _calc_dew_and_legs(res: dict[str, Any]) -> dict[str, Any]:
    """Compute Date-Equal-Weight (DEW) daily/trade metrics and S6.1 vs astock2 split attribution."""
    trades = res["all_trades"]
    dr = res["dr"]
    c300 = res["c300"]
    by_ed: dict[str, list[float]] = defaultdict(list)
    s6_r, a2_r = [], []
    for t in trades:
        r = float(t["net_ret"])
        by_ed[str(t["entry_date"])[:10]].append(r)
        if t["engine"] == "S6.1":
            s6_r.append(r)
        else:
            a2_r.append(r)
    dew_daily = [float(np.mean(v)) for v in by_ed.values()]
    return {
        "n_s6": len(s6_r),
        "n_a2": len(a2_r),
        "s6_prod_x": round(float(np.prod([1.0 + x for x in s6_r])), 2) if s6_r else 1.0,
        "a2_prod_x": round(float(np.prod([1.0 + x for x in a2_r])), 4) if a2_r else 1.0,
        "s6_wr%": round(float(np.mean([x > 0 for x in s6_r]) * 100.0), 1) if s6_r else 0.0,
        "a2_wr%": round(float(np.mean([x > 0 for x in a2_r]) * 100.0), 1) if a2_r else 0.0,
        "dew_entry_days": len(dew_daily),
        "dew_mean_trade%": round(float(np.mean(dew_daily) * 100.0), 2) if dew_daily else 0.0,
        "dew_win_days%": round(float(np.mean([x > 0 for x in dew_daily]) * 100.0), 1) if dew_daily else 0.0,
        "daily_ex300_mean_bps": round(float(np.mean(dr - c300) * 10000.0), 2),
    }


def _run_row(
    ctx: dict[str, Any],
    window_tag: str,
    mode: str,
    scheme_tag: str,
    a2_kind: str | None,
    cal: list[str],
    use_perm_only: bool,
    fee_bps: float,
    policy: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    res = eng.run_joint_simulation(
        ctx, mode=mode, a2_kind=a2_kind, cal=cal,
        use_perm_only=use_perm_only, fee_bps=fee_bps, policy=policy,
    )
    st = res["stats"]
    dw = _calc_dew_and_legs(res)
    row = {
        "window": window_tag,
        "fee_bps": int(fee_bps),
        "mode": scheme_tag,
        "backend": a2_kind or "CASH",
        **st,
        **dw,
        "bo_colls": len([c for c in res["collision_logs"] if c["type"].startswith("BO")]),
        "bo_wasted": sum(c["wasted"] for c in res["collision_logs"] if c["type"].startswith("BO")),
        "d4b_wait_cnt": len(res["d4b_wait_logs"]),
    }
    return row, res


def run_2y_matrix(ctx: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    cal_2y = ctx["cal_2y"]
    backends = [
        "RD076_TrackPool",
        "RD076_LeaderStock",
        "RD068_L54_Strict",
        "RD068_L54_Combo",
        "RD068_L53_Strict",
        "Core30_MA5_Full",
        "Core30_MA5_2611",
    ]
    rows: list[dict[str, Any]] = []
    saved_res: dict[str, Any] = {}
    for fee in (80.0, 120.0):
        r0, res0 = _run_row(ctx, "2Y_472d", "M0", "M0_Pure_S61_Cash", None, cal_2y, False, fee)
        rows.append(r0)
        saved_res[f"2Y_M0_{int(fee)}"] = res0
        for bk in backends:
            for m_tag, pol in [
                ("M1_Pure_Astock2", None),
                ("M2_Blind_Interrupt", None),
                ("M3_V253_BOLinked", None),
                ("M4_Smart_Layered", M4_POLICY_2Y),
            ]:
                mode_arg = m_tag[:2]
                rw, res_x = _run_row(ctx, "2Y_472d", mode_arg, m_tag, bk, cal_2y, False, fee, pol)
                rows.append(rw)
                if int(fee) == 120 and mode_arg == "M4":
                    saved_res[f"2Y_M4_{bk}_120"] = res_x
        if int(fee) == 120:
            for bk_abl in ("RD076_TrackPool", "RD068_L54_Combo"):
                rw_d, _ = _run_row(ctx, "2Y_472d", "M4", "M4_Abl_D12BlanketProt", bk_abl, cal_2y, False, 120.0, M4_D12_PROT_ABL)
                rows.append(rw_d)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "scenario6_2y_showdown_matrix.csv", index=False)
    return df, saved_res


def run_5y_perm_matrix(ctx: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    cal_5y = ctx["cal_5y"]
    backends_5y = ["RD068_L54_Strict", "RD068_L54_Combo", "RD068_L53_Strict"]
    rows: list[dict[str, Any]] = []
    saved_5y: dict[str, Any] = {}
    for fee in (80.0, 120.0):
        r0, res0 = _run_row(ctx, "5Y_Perm_1232d", "M0", "M0_Pure_S61_Perm", None, cal_5y, True, fee)
        rows.append(r0)
        saved_5y[f"5Y_M0_{int(fee)}"] = res0
        for bk in backends_5y:
            for m_tag, pol in [
                ("M1_Pure_Astock2", None),
                ("M2_Blind_Interrupt", None),
                ("M3_V253_BOLinked", None),
                ("M4_Smart_Layered", M4_POLICY_5Y_PERM),
            ]:
                mode_arg = m_tag[:2]
                rw, res_x = _run_row(ctx, "5Y_Perm_1232d", mode_arg, m_tag, bk, cal_5y, True, fee, pol)
                rows.append(rw)
                if int(fee) == 120 and mode_arg == "M4":
                    saved_5y[f"5Y_M4_{bk}_120"] = res_x
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "scenario6_5y_perm_control_matrix.csv", index=False)
    return df, saved_5y


def audit_extreme_top5(ctx: dict[str, Any], saved: dict[str, Any]) -> pd.DataFrame:
    """D15 Item 4: Audit Top-5 Best & Top-5 Worst trades against raw SFC_PQ + 5m bars."""
    sfc_map = ctx["sfc_map"]
    m5_map = ctx["m5_map"]
    rows: list[dict[str, Any]] = []
    targets = [
        ("2Y_M4_RD076_TrackPool_120", saved["2Y_M4_RD076_TrackPool_120"]),
        ("2Y_M4_RD068_L54_Combo_120", saved["2Y_M4_RD068_L54_Combo_120"]),
        ("5Y_M4_RD068_L54_Combo_120", saved["5Y_M4_RD068_L54_Combo_120"]),
    ]
    for src_tag, res in targets:
        df_t = pd.DataFrame(res["all_trades"])
        if df_t.empty:
            continue
        top5 = df_t.sort_values("net_ret", ascending=False).head(5).assign(extremum="TOP5_WIN")
        bot5 = df_t.sort_values("net_ret", ascending=True).head(5).assign(extremum="TOP5_LOSS")
        for r in pd.concat([top5, bot5], ignore_index=True).itertuples(index=False):
            c_raw = str(r.code6)
            c0 = c_raw.split("|")[0].strip().zfill(6)
            ed, xd = str(r.entry_date)[:10], str(r.exit_date)[:10]
            eh, xh = int(r.entry_hhmm), int(r.exit_hhmm)
            sr_in = sfc_map.get((c0, ed))
            sr_ex = sfc_map.get((c0, xd))
            in_px = (sr_in["ao"] if (eh <= 925 and sr_in) else (eng._5m_bar_px(m5_map, sfc_map, c0, ed, eh) or (sr_in["adj_close"] if sr_in else 0.0)))
            ex_px = (sr_ex["ao"] if (xh <= 925 and sr_ex) else (eng._5m_bar_px(m5_map, sfc_map, c0, xd, xh) or (sr_ex["adj_close"] if sr_ex else 0.0)))
            raw_gross_pct = round((ex_px / in_px - 1.0) * 100.0, 2) if (in_px and ex_px and in_px > 0) else None
            in_st = bool(sr_in["is_st"]) if sr_in else None
            in_yizi_zt = bool(sr_in["is_yizi"] and sr_in["is_zt"]) if sr_in else None
            ex_yizi_dt = bool(sr_ex["is_yizi"] and sr_ex["is_dt"]) if sr_ex else None
            in_amt = round(float(sr_in["amt_yi"]), 2) if sr_in else None
            ok_raw = bool(sr_in and sr_ex and (not in_st) and (not in_yizi_zt) and (in_amt is not None and in_amt > 0.05))
            raw_nm = getattr(r, "name", "")
            nm_str = str(raw_nm) if (raw_nm is not None and pd.notna(raw_nm)) else ""
            rows.append({
                "source": src_tag,
                "extremum": r.extremum,
                "engine": r.engine,
                "strategy": r.strategy,
                "code6": c_raw,
                "name": nm_str,
                "entry_date": ed,
                "entry_hhmm": eh,
                "exit_date": xd,
                "exit_hhmm": xh,
                "reported_net_ret%": round(float(r.net_ret) * 100.0, 2),
                "raw_sfc_5m_leg0_gross%": raw_gross_pct,
                "in_open_raw": round(float(sr_in["open"]), 2) if sr_in else None,
                "ex_close_raw": round(float(sr_ex["close"]), 2) if sr_ex else None,
                "in_amt_yi": in_amt,
                "in_is_st": in_st,
                "in_is_yizi_zt": in_yizi_zt,
                "ex_is_yizi_dt": ex_yizi_dt,
                "audit_status": "PASS_RAW_CLEAN" if ok_raw else "CHECK_ANOMALY",
            })
    df_aud = pd.DataFrame(rows)
    df_aud.to_csv(OUT / "extreme_trades_top5_audit.csv", index=False)
    return df_aud


def main() -> None:
    t0 = time.time()
    ctx = lib.load_all_context()
    df_2y, saved_2y = run_2y_matrix(ctx)
    df_5y, saved_5y = run_5y_perm_matrix(ctx)
    df_aud = audit_extreme_top5(ctx, {**saved_2y, **saved_5y})

    print("=== 2Y SHOWDOWN (120 bps) ===")
    p2 = df_2y[df_2y["fee_bps"] == 120][["mode", "backend", "nav", "cagr%", "mdd%", "calmar", "ex300_pp", "n_s6", "n_a2", "a2_prod_x", "wr%", "plr"]]
    print(p2.to_string(index=False))

    print("\n=== 5Y PERMANENT CONTROL (120 bps) ===")
    p5 = df_5y[df_5y["fee_bps"] == 120][["mode", "backend", "nav", "cagr%", "mdd%", "calmar", "ex300_pp", "n_s6", "n_a2", "a2_prod_x", "wr%", "plr"]]
    print(p5.to_string(index=False))

    print("\n=== EXTREME TOP5 AUDIT SUMMARY ===")
    print(df_aud["audit_status"].value_counts().to_string())
    print(f"\n[Step 2 Showdown DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
