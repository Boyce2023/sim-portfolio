#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_gate5_multiwatch_and_report.py — Gate 5 S4.5 Empty-Day Multi-Watch & Wave 2A Report."""
from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
SIM = CUR.parent.parent.parent
JW_DIR = SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit"
for _p in (CUR, JW_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _jw_common as jwc  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _jw_assembler as jwa  # noqa: E402
import _jw_eval as jwe  # noqa: E402
import _w2a5m_common as wc  # noqa: E402

LIST1_FLAGS = {"G_A4_18", "L4_F05_sr", "L4_F08_yz20", "L2_rk_slope", "S34_pos20_50"}


def _make_gate5_rk(pm: dict[str, float], sp: dict[str, float]):
    base_rk = jwc.make_joint_rank_key(pm, sp, "arch_a")

    def _rk(r: dict[str, Any], dt: str = "", m: Any = None) -> tuple:
        sid = str(r["sid"])
        if sid.startswith("s_intra_"):
            return (2, int(r["buy_hhmm"]), float(r.get("intra_prio", 50.0)), -float(r.get("score", 0.0)), str(r["code6"]))
        k = base_rk(r, dt, m)
        return (int(k[0]),) + k[1:]

    return _rk


def _to_wave5b_rows(df_tr: pd.DataFrame, rules_filter: list[tuple[str, str, str]], prio_map: dict[str, float]) -> pd.DataFrame:
    if df_tr.empty:
        return pd.DataFrame()
    parts = []
    for leg, nr, xr in rules_filter:
        m = (df_tr["leg"] == leg) & (df_tr["node_rule"] == nr) & (df_tr["exit_rule"] == xr)
        sub = df_tr.loc[m].copy()
        if sub.empty:
            continue
        sub["intra_prio"] = prio_map.get(leg, 50.0)
        parts.append(sub)
    if not parts:
        return pd.DataFrame()
    df_sel = pd.concat(parts, ignore_index=True)
    # Per (buy_date, code6), keep earliest chronological fill across selected rules on that stock
    df_sel = df_sel.sort_values(["buy_date", "code6", "buy_hhmm", "intra_prio", "node_rule"]).drop_duplicates(["buy_date", "code6"], keep="first")
    rows = []
    for r in df_sel.itertuples(index=False):
        rows.append({
            "buy_date": str(r.buy_date)[:10], "buy_hhmm": int(r.buy_hhmm),
            "exit_date": str(r.exit_date)[:10], "exit_hhmm": int(r.exit_hhmm),
            "code6": str(r.code6).zfill(6), "name": str(r.name),
            "sid": f"s_intra_{r.leg}", "strategy": f"intra_{r.node_rule}",
            "tier": f"{r.node_rule}_{r.exit_rule}", "leg": str(r.leg),
            "score": float(r.score), "net_ret": float(r.net_ret_080),
            "is_untrig": False, "mtm_pairs_json": json.dumps(r.mtm_080),
            "tie_amt_bps": 0.0, "sig_date": str(r.sig_date)[:10],
            "mkt_ice_3d_max": np.nan, "is_wide": True, "k_wide": 1, "k_nec": 1,
            "wide_tags": f"{r.node_rule}|{r.exit_rule}", "intra_prio": float(r.intra_prio),
        })
    return pd.DataFrame(rows)


def _narrow_active_dates(df_base: pd.DataFrame, cal: list[str], prev_map: dict[str, str], zdjk_fn: Any, apply_zdjk: bool, apply_u6: bool, mkt_amt_map: dict[str, float]) -> set[str]:
    active: set[str] = set()
    by_dt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in df_base.to_dict("records"):
        by_dt[str(r["buy_date"])[:10]].append(r)
    for buy_d in cal:
        prev_td = prev_map.get(buy_d, "")
        for r in by_dt.get(buy_d, []):
            sd_raw = r.get("sig_date")
            sd = str(sd_raw)[:10] if (sd_raw is not None and pd.notna(sd_raw) and str(sd_raw)[:4].isdigit()) else prev_td
            if apply_zdjk and zdjk_fn is not None and zdjk_fn(sd, buy_d, str(r["code6"])):
                continue
            if apply_u6 and str(r["sid"]) == "s_5ban" and mkt_amt_map.get(sd, 0.0) >= 2.2:
                continue
            active.add(buy_d)
            break
    return active


def _calc_120bps_nav(r_res: dict[str, Any], lo: str, hi: str) -> tuple[float, float]:
    """Compute exact 120bps NAV and MDD% from run_daybyday_forward_mirror result via -40bps exit adjustment."""
    cal = r_res["cal"]
    d2i = {d: i for i, d in enumerate(cal)}
    dr80 = np.array(r_res["dr"], dtype=np.float64)
    dm120 = 1.0 + dr80
    scale = (1.0 - 0.0120) / (1.0 - 0.0080)
    tdf = r_res["tdf"]
    if not tdf.empty:
        for ed in tdf["exit_date"].astype(str).str[:10]:
            idx = d2i.get(ed)
            if idx is not None:
                dm120[idx] *= scale
    idx_slice = [i for i, d in enumerate(cal) if lo <= d <= hi]
    if not idx_slice:
        return 1.0, 0.0
    nav = np.cumprod(dm120[idx_slice])
    peak = np.maximum.accumulate(np.concatenate(([1.0], nav)))[1:]
    mdd = float(np.min(nav / peak - 1.0) * 100.0)
    return round(float(nav[-1]), 2), round(mdd, 2)


def _eval_gate5_scenario(
    tag: str, base: dict[str, Any], b2_nar: pd.DataFrame, b3_nar: pd.DataFrame,
    base_t2: pd.DataFrame, base_t3: pd.DataFrame,
    act2: set[str], act3: set[str], df_intra: pd.DataFrame, empty_only: bool,
) -> dict[str, Any]:
    rp = base["raw_pit"]
    if df_intra.empty:
        v2, v3 = b2_nar.copy(), b3_nar.copy()
    else:
        di2 = df_intra[df_intra["buy_date"] < "2025-01-01"].copy()
        di3 = df_intra[df_intra["buy_date"] >= "2025-01-01"].copy()
        if empty_only:
            di2 = di2[~di2["buy_date"].isin(act2)].copy()
            di3 = di3[~di3["buy_date"].isin(act3)].copy()
        v2 = pd.concat([b2_nar, di2], ignore_index=True) if not di2.empty else b2_nar.copy()
        v3 = pd.concat([b3_nar, di3], ignore_index=True) if not di3.empty else b3_nar.copy()

    rk2 = _make_gate5_rk(base["pm_h"], base["sp_h"])
    rk3 = _make_gate5_rk(base["pm_l"], base["sp_l"])
    r2 = fe.run_daybyday_forward_mirror(base["assets"], v2, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    r3 = fe.run_daybyday_forward_mirror(base["assets"], v3, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])

    m2 = fe.calc_full_d15_metrics(r2["dr"], r2["dr"], r2["c300"], r2["tdf"], r2["cal"], "2021-11-16", "2024-12-31")
    m3 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2025-02-13", "2026-12-03")
    m26 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2026-01-01", "2026-12-03")
    lk2 = jwe._strip_luck_joint(base["assets"], b2_nar, base_t2, v2, r2["tdf"], rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], base["zdjk_fn"], False, False, rp["mkt_amt_t"], rp["ice_3d_max"], False)
    lk3 = jwe._strip_luck_joint(base["assets"], b3_nar, base_t3, v3, r3["tdf"], rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], base["zdjk_fn"], True, True, rp["mkt_amt_t"], rp["ice_3d_max"], True)
    m2_120, _ = _calc_120bps_nav(r2, "2021-11-16", "2024-12-31")
    m3_120, _ = _calc_120bps_nav(r3, "2025-02-13", "2026-12-03")
    o26_120, _ = _calc_120bps_nav(r3, "2026-01-01", "2026-12-03")
    in2 = int(r2["tdf"]["sid"].astype(str).str.startswith("s_intra_").sum()) if not r2["tdf"].empty else 0
    in3 = int(r3["tdf"]["sid"].astype(str).str.startswith("s_intra_").sum()) if not r3["tdf"].empty else 0
    in26 = int((r3["tdf"]["sid"].astype(str).str.startswith("s_intra_") & (r3["tdf"]["buy_date"] >= "2026-01-01")).sum()) if not r3["tdf"].empty else 0
    return {
        "tag": tag, "empty_only": empty_only,
        "m2_n": m2["n"], "m2_in": in2, "m2_wr%": m2["wr%"], "m2_80x": m2["nav_80x"], "m2_120x": m2_120, "m2_mdd%": m2["mdd%"], "m2_stCasc": lk2["stripCasc_80x"], "m2_stTop1": lk2["stripTop1_80x"],
        "m3_n": m3["n"], "m3_in": in3, "m3_wr%": m3["wr%"], "m3_80x": m3["nav_80x"], "m3_120x": m3_120, "m3_mdd%": m3["mdd%"], "m3_stCasc": lk3["stripCasc_80x"], "m3_stTop1": lk3["stripTop1_80x"],
        "o26_n": m26["n"], "o26_in": in26, "o26_wr%": m26["wr%"], "o26_80x": m26["nav_80x"], "o26_120x": o26_120, "o26_mdd%": m26["mdd%"],
    }


def main() -> None:
    print("[Step 3] Loading joint base & step2 trades...", flush=True)
    base = jwa.load_joint_base()
    rp = base["raw_pit"]
    s2 = pickle.load(open(wc.OUT_DIR / "step2_results.pkl", "rb"))
    tdf = s2["trades_df"]

    b2_nar, b3_nar = jwa.assemble_joint_dfs(base, LIST1_FLAGS, set(), sh_cb_mode="CB_thresh5_preW1")
    rk2 = _make_gate5_rk(base["pm_h"], base["sp_h"])
    rk3 = _make_gate5_rk(base["pm_l"], base["sp_l"])
    base_r2 = fe.run_daybyday_forward_mirror(base["assets"], b2_nar, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    base_r3 = fe.run_daybyday_forward_mirror(base["assets"], b3_nar, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])
    act2 = _narrow_active_dates(b2_nar, base["cal_h"], base["prev_all"], base["zdjk_fn"], False, False, rp["mkt_amt_t"])
    act3 = _narrow_active_dates(b3_nar, base["cal_l"], base["prev_all"], base["zdjk_fn"], True, True, rp["mkt_amt_t"])

    prio = {"L1c_s3to4_miss1030": 1.0, "L2a_shigh_op2neg_SUB2_100": 2.0, "L1_s3to4_low_sc90": 3.0, "L1b_s3to4_low_sc84_89": 4.0}
    specs: list[tuple[str, list[tuple[str, str, str]], bool]] = [
        ("00_List1_Narrow_BASE", [], True),
        ("G5_Niche_SHigh_Op2Neg", [("L2a_shigh_op2neg_SUB2_100", "N1_Push3_VWAP", "X2_ZTRide_ElseT1Cut"), ("L2a_shigh_op2neg_SUB2_100", "N2_BreakAMHigh", "X1_T1Close")], True),
        ("G5_Niche_Miss1030_PostUntrig", [("L1c_s3to4_miss1030", "N2_VWAP_Reclaim", "X3_Asym_T1OpenCut_T2C"), ("L1c_s3to4_miss1030", "N3_PM_BreakHigh", "X1_T1Close")], False),
        ("G5_Niche_Miss1030_Halfway6", [("L1c_s3to4_miss1030", "N1_Halfway6", "X1_T1Close"), ("L1c_s3to4_miss1030", "N2_VWAP_Reclaim", "X3_Asym_T1OpenCut_T2C")], False),
        ("G5_S34Low_Node2_3_Multi", [("L1_s3to4_low_sc90", "N2_BreakAMHigh", "X1_T1Close"), ("L1_s3to4_low_sc90", "N2_VWAP_Reclaim", "X1_T1Close"), ("L1_s3to4_low_sc90", "N3_PM_VolTurn", "X1_T1Close"), ("L1_s3to4_low_sc90", "N3_TailStrong", "X1_T1Close")], True),
        ("G5_S34Low_Node1_Weak2Strong", [("L1_s3to4_low_sc90", "N1_RedVWAP", "X1_T1Close"), ("L1_s3to4_low_sc90", "N1_Push3_VWAP", "X1_T1Close"), ("L1_s3to4_low_sc90", "N1_Halfway6", "X1_T1Close")], True),
        ("G5_AllGate0Pass_Node2_3_Watch", [("L2a_shigh_op2neg_SUB2_100", "N2_BreakAMHigh", "X1_T1Close"), ("L1_s3to4_low_sc90", "N2_BreakAMHigh", "X1_T1Close"), ("L1_s3to4_low_sc90", "N2_VWAP_Reclaim", "X1_T1Close"), ("L1_s3to4_low_sc90", "N3_TailStrong", "X1_T1Close")], True),
        ("G5_AllGate0Pass_Full8Nodes", [("L1_s3to4_low_sc90", nr, "X1_T1Close") for nr in wc.NODE_RULES] + [("L2a_shigh_op2neg_SUB2_100", nr, "X1_T1Close") for nr in wc.NODE_RULES], True),
    ]

    g5_rows = []
    for tag, rules, emp_only in specs:
        df_i = _to_wave5b_rows(tdf, rules, prio) if rules else pd.DataFrame()
        row = _eval_gate5_scenario(tag, base, b2_nar, b3_nar, base_r2["tdf"], base_r3["tdf"], act2, act3, df_i, emp_only)
        g5_rows.append(row)
        print(f"  [{tag:28s}] M2={row['m2_80x']}x (in={row['m2_in']},stCasc={row['m2_stCasc']}x,stTop1={row['m2_stTop1']}x,MDD={row['m2_mdd%']}%) | M3={row['m3_80x']}x (in={row['m3_in']},stCasc={row['m3_stCasc']}x,MDD={row['m3_mdd%']}%) | 26OOS={row['o26_80x']}x (in={row['o26_in']})", flush=True)

    g5_df = pd.DataFrame(g5_rows)
    g5_df.to_csv(wc.OUT_DIR / "gate5_multiwatch_results.csv", index=False)

    # Export clean metrics JSON
    cov_df = pd.read_csv(wc.OUT_DIR / "gate0_coverage_audit.csv")
    m_df = pd.read_csv(wc.OUT_DIR / "step2_per_leg_node_metrics.csv")
    out_json = {
        "verdict": "FAIL_LOW_OPEN_NODES__WATCH_MISS1030_ONLY",
        "gate0_coverage": cov_df.to_dict("records"),
        "gate5_multiwatch": g5_rows,
        "per_leg_highlights": m_df[m_df["leg"].isin(["L1_s3to4_low_sc90", "L1b_s3to4_low_sc84_89", "L1c_s3to4_miss1030", "L2a_shigh_op2neg_SUB2_100", "L3_s4to5_out_sc114"])].to_dict("records"),
    }
    (wc.OUT_DIR / "wave2a_s45_5m_metrics.json").write_text(json.dumps(out_json, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
