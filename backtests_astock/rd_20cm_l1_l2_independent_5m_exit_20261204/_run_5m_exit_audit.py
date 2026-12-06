#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_run_5m_exit_audit.py — Independent 5m intraday exit audit for L2_Inst and L1_LowOpen."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"

for _p in (
    str(OUT_DIR),
    str(SIM / "backtests_astock/rd_20cm_l2_l4_independent_cap_audit_20261204"),
    str(SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"),
    str(SIM / "backtests_astock/rd_s41_intraday_tail_refill_audit_20261204"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _audit_lib as al  # noqa: E402
import _exit_5m_lib as ex5  # noqa: E402
import _s41_refill_lib as s41  # noqa: E402
import _u31_data_lib as pdl  # noqa: E402
import _u31_scorers as sc  # noqa: E402
import _u31_sim_lib as sl  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import _yf_metrics_lib as yml  # noqa: E402


def build_l1_df(d: dict[str, Any], ns: dict[str, tuple[float, float]], cfg: dict[str, float] | None = None, pm: np.ndarray | None = None) -> pd.DataFrame:
    c = {**sc.DEFAULT_CFG, **(cfg or {})}
    l1 = d["l1"].copy()
    t1, s1 = ns["L1"]
    l1["score_uni"] = 70.0 + (l1["score_l1"].to_numpy(float) - t1) / s1 * 10.0 + sc._compute_pillar_deltas(l1, "L1", c, al.FINAL_4_ACT, pm)
    f = l1[l1["score_uni"] >= c["thr_uni"]].copy()
    f = f.sort_values(["dt", "c6", "score_uni", "prev_stk_amt_mkt_bps"], ascending=[True, True, False, False], kind="mergesort")
    return f.drop_duplicates(["dt", "c6"], keep="first").reset_index(drop=True)


def build_l2_df(d: dict[str, Any], ns: dict[str, tuple[float, float]], cfg: dict[str, float] | None = None, pm: np.ndarray | None = None) -> pd.DataFrame:
    c = {**sc.DEFAULT_CFG, **(cfg or {})}
    src = d["l2_all"][d["l2_all"]["prev_lhb_inst_net_yi"].fillna(0.0) >= 0.8].copy()
    thr, sd = ns["L2"]
    src["base_score"] = 70.0 + (src["score_l2"].to_numpy(float) - thr) / sd * 10.0 + c["l2_shift"]
    src["score_uni"] = src["base_score"] + sc._compute_pillar_deltas(src, "L2", c, al.FINAL_4_ACT, pm)
    f = src[src["score_uni"] >= c["thr_uni"]].copy()
    f = f.sort_values(["dt", "c6", "score_uni", "stk_amt_mkt_bps"], ascending=[True, True, False, False], kind="mergesort")
    return f.drop_duplicates(["dt", "c6"], keep="first").reset_index(drop=True)


def get_specs() -> list[tuple[str, dict[str, Any]]]:
    return [
        ("E0_Base_CloseZTRide", {"mode": "E0"}),
        ("E1a_1000_pk8_dd35", {"mode": "E1", "use_e1": True, "e1_min_hhmm": 1005, "e1_peak_thr": 0.08, "e1_dd_pp": 0.035, "e1_never_sealed": False}),
        ("E1a_NS_1000_pk8_dd35", {"mode": "E1", "use_e1": True, "e1_min_hhmm": 1005, "e1_peak_thr": 0.08, "e1_dd_pp": 0.035, "e1_never_sealed": True}),
        ("E1b_1315_pk8_dd35", {"mode": "E1", "use_e1": True, "e1_min_hhmm": 1315, "e1_peak_thr": 0.08, "e1_dd_pp": 0.035, "e1_never_sealed": False}),
        ("E1c_1000_pk6_dd35", {"mode": "E1", "use_e1": True, "e1_min_hhmm": 1005, "e1_peak_thr": 0.06, "e1_dd_pp": 0.035, "e1_never_sealed": False}),
        ("E1d_1000_pk10_dd35", {"mode": "E1", "use_e1": True, "e1_min_hhmm": 1005, "e1_peak_thr": 0.10, "e1_dd_pp": 0.035, "e1_never_sealed": False}),
        ("E1s_1000_pk8_dd50", {"mode": "E1", "use_e1": True, "e1_min_hhmm": 1005, "e1_peak_thr": 0.08, "e1_dd_pp": 0.050, "e1_never_sealed": False}),
        ("E1s_1315_pk6_dd45", {"mode": "E1", "use_e1": True, "e1_min_hhmm": 1315, "e1_peak_thr": 0.06, "e1_dd_pp": 0.045, "e1_never_sealed": False}),
        ("E1s_1000_pk10_dd50", {"mode": "E1", "use_e1": True, "e1_min_hhmm": 1005, "e1_peak_thr": 0.10, "e1_dd_pp": 0.050, "e1_never_sealed": False}),
        ("E1s_1315_pk12_dd50", {"mode": "E1", "use_e1": True, "e1_min_hhmm": 1315, "e1_peak_thr": 0.12, "e1_dd_pp": 0.050, "e1_never_sealed": False}),
        ("E2a_1330_neg0", {"mode": "E2", "use_e2": True, "e2_min_hhmm": 1330, "e2_neg_thr": 0.0}),
        ("E2b_1400_neg0", {"mode": "E2", "use_e2": True, "e2_min_hhmm": 1400, "e2_neg_thr": 0.0}),
        ("E2s_1330_neg2", {"mode": "E2", "use_e2": True, "e2_min_hhmm": 1330, "e2_neg_thr": -0.02}),
        ("E2s_1400_neg2", {"mode": "E2", "use_e2": True, "e2_min_hhmm": 1400, "e2_neg_thr": -0.02}),
        ("E2s_1400_neg3", {"mode": "E2", "use_e2": True, "e2_min_hhmm": 1400, "e2_neg_thr": -0.03}),
        ("E3a_1030_pk10_vd4", {"mode": "E3", "use_e3": True, "e3_by_hhmm": 1030, "e3_peak_thr": 0.10, "e3_vwap_drop_pp": 0.04, "e3_drop_mode": "below_vwap"}),
        ("E3b_1030_pk10_pkd4", {"mode": "E3", "use_e3": True, "e3_by_hhmm": 1030, "e3_peak_thr": 0.10, "e3_vwap_drop_pp": 0.04, "e3_drop_mode": "below_peak_and_vwap"}),
        ("E3s_1030_pk8_vd2", {"mode": "E3", "use_e3": True, "e3_by_hhmm": 1030, "e3_peak_thr": 0.08, "e3_vwap_drop_pp": 0.02, "e3_drop_mode": "below_vwap"}),
        ("E3s_1030_pk8_pkd4", {"mode": "E3", "use_e3": True, "e3_by_hhmm": 1030, "e3_peak_thr": 0.08, "e3_vwap_drop_pp": 0.04, "e3_drop_mode": "below_peak_and_vwap"}),
    ]


def eval_leg_spec(
    leg_df: pd.DataFrame,
    leg_name: str,
    d: dict[str, Any],
    d20: dict[str, dict[str, Any]],
    bars_map: dict[tuple[str, str], np.ndarray],
    adjc: dict[tuple[str, str], float],
    all_dts: list[str],
    spec: dict[str, Any],
    fill_mode: str = "next_open",
) -> dict[str, Any]:
    """Evaluate one exit spec on a single leg independently (1-slot + Daily EW, 30bps & 80bps)."""
    rows = []
    trig_counts: dict[str, int] = {}
    tie_col = "stk_amt_mkt_bps" if leg_name == "L2_Inst" else "prev_stk_amt_mkt_bps"
    for r in leg_df.itertuples(index=False):
        c6 = str(r.c6).zfill(6)
        bd = str(r.dt)[:10]
        dc = d20.get(c6)
        if spec.get("mode") == "E0_Hybrid_L1":
            # Exact current S4.1 L1 hybrid (open_ret in [-0.10, -0.03] -> v11_4b, else simp_ztride)
            op_r = float(r.open_ret)
            ret30 = float(r.v11_4b_ret_030) if (-0.10 <= op_r <= -0.03) else float(r.simp_ret_030)
            ed = str(r.v11_4b_exit_date) if (-0.10 <= op_r <= -0.03) else str(r.simp_exit_date)
            ret_gross = (1.0 + ret30) / (1.0 - 0.003) - 1.0
            trig = "E0_V11Hyb"
        else:
            ex = ex5.sim_5m_exit_one(c6, dc, bd, bars_map, spec, fee=0.0, fill_mode=fill_mode)
            ret_gross = float(ex["net_ret"])
            ed = str(ex["exit_date"])
            trig = str(ex["trig_rule"])
        if not np.isfinite(ret_gross):
            continue
        trig_counts[trig] = trig_counts.get(trig, 0) + 1
        rows.append({
            "dt": bd, "exit_dt": ed, "hhmm": 925, "c6": c6,
            "name": getattr(r, "name", c6), "ret_gross": ret_gross,
            "score": float(r.score_uni), "tie_bps": float(getattr(r, tie_col, 0.0) or 0.0),
            "buy_ao": float(r.adj_open), "leg": leg_name, "trig_rule": trig,
        })
    cands = pd.DataFrame(rows)
    ev = al.eval_standalone_d15(cands, d, adjc, all_dts, n_slots=1, sim_mode="fifo")
    for ep in ("dev_2025", "oos_2026", "full"):
        ev[ep].pop("_picked", None)
        ev[ep].pop("_dr30", None)
    ev["trig_counts_all"] = trig_counts
    if not cands.empty:
        ev["trig_counts_dev"] = cands[cands["dt"] <= pdl.DEV_HI]["trig_rule"].value_counts().to_dict()
        ev["trig_counts_oos"] = cands[cands["dt"] >= pdl.OOS_LO]["trig_rule"].value_counts().to_dict()
    ev["cands_df"] = cands
    return ev


def run_pert50_leg(
    leg_name: str,
    d: dict[str, Any],
    ns: dict[str, tuple[float, float]],
    d20: dict[str, dict[str, Any]],
    bars_map: dict[tuple[str, str], np.ndarray],
    adjc: dict[tuple[str, str], float],
    all_dts: list[str],
    spec: dict[str, Any],
    base_dev_cal: float,
    base_oos_cal: float,
    base_dev_ew: float,
    base_oos_ew: float,
) -> dict[str, Any]:
    """50x +-10% joint perturbation of pillar weights, thr_uni, and exit parameters."""
    rng = np.random.default_rng(20261204)
    dev_beat_cal, oos_beat_cal, both_beat_cal = 0, 0, 0
    dev_beat_ew, oos_beat_ew, pass_80_ex3 = 0, 0, 0
    dev_cals, oos_cals, dev_navs, oos_navs, oos_m30s, oos_m80s = [], [], [], [], [], []
    for _ in range(50):
        pm = rng.uniform(0.90, 1.10, size=8)
        thr_p = 70.0 * float(rng.uniform(0.97, 1.03))
        cfg_p = {**sc.DEFAULT_CFG, "thr_uni": thr_p}
        ldf = build_l2_df(d, ns, cfg_p, pm) if leg_name == "L2_Inst" else build_l1_df(d, ns, cfg_p, pm)
        sp_p = dict(spec)
        for k in ("e1_peak_thr", "e1_dd_pp", "e3_peak_thr", "e3_vwap_drop_pp"):
            if k in sp_p:
                sp_p[k] = float(sp_p[k]) * float(rng.uniform(0.90, 1.10))
        if "e2_neg_thr" in sp_p and float(sp_p["e2_neg_thr"]) != 0.0:
            sp_p["e2_neg_thr"] = float(sp_p["e2_neg_thr"]) * float(rng.uniform(0.90, 1.10))
        ev = eval_leg_spec(ldf, leg_name, d, d20, bars_map, adjc, all_dts, sp_p)
        d25, o26 = ev["dev_2025"], ev["oos_2026"]
        dev_cals.append(d25["calmar"]); oos_cals.append(o26["calmar"])
        dev_navs.append(d25["nav"]); oos_navs.append(o26["nav"])
        oos_m30s.append(o26["avg_30bps_pct"]); oos_m80s.append(o26["avg_80bps_pct"])
        if d25["calmar"] > base_dev_cal:
            dev_beat_cal += 1
        if o26["calmar"] > base_oos_cal:
            oos_beat_cal += 1
        if d25["calmar"] > base_dev_cal and o26["calmar"] > base_oos_cal:
            both_beat_cal += 1
        if d25["daily_ew"]["mean_pct"] > base_dev_ew:
            dev_beat_ew += 1
        if o26["daily_ew"]["mean_pct"] > base_oos_ew:
            oos_beat_ew += 1
        if o26["avg_80bps_pct"] > 0 and o26["ex3_80bps_pct"] > 0:
            pass_80_ex3 += 1
    return {
        "n_runs": 50,
        "dev_beat_cal_cnt": dev_beat_cal, "oos_beat_cal_cnt": oos_beat_cal,
        "both_beat_cal_cnt": both_beat_cal,
        "dev_beat_ew_cnt": dev_beat_ew, "oos_beat_ew_cnt": oos_beat_ew,
        "pass_oos_80bps_ex3_cnt": pass_80_ex3,
        "dev_nav_med": round(float(np.median(dev_navs)), 4),
        "oos_nav_med": round(float(np.median(oos_navs)), 4),
        "dev_cal_med": round(float(np.median(dev_cals)), 2),
        "oos_cal_med": round(float(np.median(oos_cals)), 2),
        "oos_30bps_med": round(float(np.median(oos_m30s)), 3),
        "oos_80bps_med": round(float(np.median(oos_m80s)), 3),
    }


def build_s41_morn_recs(
    assets: dict[str, Any],
    d: dict[str, Any],
    ns: dict[str, tuple[float, float]],
    bars_map: dict[tuple[str, str], np.ndarray],
    l2_spec: dict[str, Any],
    l1_spec: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Build exact 030 & 080 S4.1 morning 20cm records (L1/L2/L4) with independent exit specs."""
    d20 = assets["d20"]
    mkt_risk, stk_inst = assets["mkt_risk_full"], assets["stk_inst_full"]
    u = sc.build_unified_candidates(d, ns, None, al.FINAL_4_ACT, "v11_4b_hybrid", "batch_1125_1400", True)
    u = u[u["leg"].isin({"L1_LowOpen", "L2_Inst", "L4_V11_DeepOpen"})].copy().reset_index(drop=True)
    l1_raw = d["l1"].set_index(["dt", "c6"])
    out: dict[str, list[dict[str, Any]]] = {"030": [], "080": []}

    for fm, fee in [("030", 0.0030), ("080", 0.0080)]:
        recs = []
        for r in u.itertuples(index=False):
            bd, c6, leg = str(r.dt)[:10], str(r.c6).zfill(6), str(r.leg)
            dc = d20.get(c6)
            if dc is None or bd not in dc["d2i"]:
                continue
            b0 = dc["d2i"][bd]
            if leg == "L4_V11_DeepOpen":
                ex = ydl.sim_v11_4branch_exact(dc, bd, mkt_risk, stk_inst, c6, fee=fee)
                br, is_b2 = ex["branch"], ex["is_b2"]
            elif leg == "L2_Inst":
                ex = ex5.sim_5m_exit_one(c6, dc, bd, bars_map, l2_spec, fee=fee, fill_mode="next_open")
                br, is_b2 = ex["trig_rule"], False
            else:
                if l1_spec.get("mode") == "E0_Hybrid_L1":
                    prev_c = float(dc["close"][b0 - 1]) if b0 > 0 else float(dc["open"][b0])
                    op_r = float(dc["open"][b0]) / prev_c - 1.0 if prev_c > 0 else 0.0
                    if -0.10 <= op_r <= -0.03:
                        ex = ydl.sim_v11_4branch_exact(dc, bd, mkt_risk, stk_inst, c6, fee=fee)
                        br, is_b2 = ex["branch"], ex["is_b2"]
                    else:
                        ex = ex5.sim_5m_exit_one(c6, dc, bd, bars_map, {"mode": "E0"}, fee=fee, fill_mode="next_open")
                        br, is_b2 = "Simple2", False
                else:
                    ex = ex5.sim_5m_exit_one(c6, dc, bd, bars_map, l1_spec, fee=fee, fill_mode="next_open")
                    br, is_b2 = ex["trig_rule"], False
            if not np.isfinite(ex["net_ret"]):
                continue
            recs.append({
                "buy_date": bd, "buy_hhmm": 925, "exit_date": str(ex["exit_date"])[:10],
                "exit_hhmm": int(ex["exit_hhmm"]), "code6": c6, "name": str(r.name),
                "strategy": "20cm_tail", "tier": leg, "leg": leg, "score": float(r.score),
                "net_ret": float(ex["net_ret"]), "is_untrig": False,
                "mtm_pairs_json": json.dumps(ex["mtm"]),
                "tie_amt_bps": float(r.tie_bps), "v11_branch": br,
                "is_b2_multiday": bool(is_b2), "d1_is_zt": bool(dc["is_zt"][b0]),
            })
        out[fm] = recs
    return out


def _fmt_ev(name: str, ev: dict[str, Any]) -> dict[str, Any]:
    d25, o26 = ev["dev_2025"], ev["oos_2026"]
    return {
        "variant": name,
        "DEV_n": d25["n"], "DEV_wr": d25["wr_pct"], "DEV_30b": d25["avg_30bps_pct"], "DEV_80b": d25["avg_80bps_pct"],
        "DEV_ex3": d25["ex3_pct"], "DEV_ew30": d25["daily_ew"]["mean_pct"], "DEV_nav": d25["nav"],
        "DEV_mdd": d25["mdd_pct"], "DEV_cal": d25["calmar"],
        "OOS_n": o26["n"], "OOS_wr": o26["wr_pct"], "OOS_30b": o26["avg_30bps_pct"], "OOS_80b": o26["avg_80bps_pct"],
        "OOS_ex3": o26["ex3_pct"], "OOS_ew30": o26["daily_ew"]["mean_pct"], "OOS_nav": o26["nav"],
        "OOS_mdd": o26["mdd_pct"], "OOS_cal": o26["calmar"],
        "trig_dev": ev.get("trig_counts_dev", {}), "trig_oos": ev.get("trig_counts_oos", {}),
    }


def main() -> None:
    t0 = time.time()
    d, ns, adjc, all_dts, pit_info = al.load_and_verify_pit_data()
    with open(SIM / "backtests_astock/rd_20cm_sector_playbooks_20261204/_cache/daily_idx20_full.pkl", "rb") as f:
        d20 = pickle.load(f)

    pq_5m = CACHE_DIR / "exit_5m_l1_l2.parquet"
    bars_map = ex5.build_5m_map(pq_5m)
    l2_df = build_l2_df(d, ns)
    l1_df = build_l1_df(d, ns)

    # 1. Coverage & price alignment verification
    cov_report = {}
    for lname, df_leg in [("L2_Inst", l2_df), ("L1_LowOpen", l1_df)]:
        t1_tot, t1_hit, max_open_diff = 0, 0, 0.0
        for r in df_leg.itertuples(index=False):
            c6, bd = str(r.c6).zfill(6), str(r.dt)[:10]
            dc = d20.get(c6)
            if not dc or bd not in dc["d2i"]:
                continue
            b0 = dc["d2i"][bd]
            if b0 + 1 >= len(dc["dates"]):
                continue
            t1_dt = dc["dates"][b0 + 1]
            t1_tot += 1
            arr = bars_map.get((c6, t1_dt))
            if arr is not None and len(arr) >= 2:
                t1_hit += 1
                d_op = float(dc["open"][b0 + 1])
                if d_op > 0 and arr[0, 1] > 0:
                    max_open_diff = max(max_open_diff, abs(arr[0, 1] / d_op - 1.0))
        cov_report[lname] = {
            "total_trades": int(len(df_leg)), "actionable_t1": t1_tot, "covered_t1": t1_hit,
            "coverage_pct": round(t1_hit / max(1, t1_tot) * 100.0, 2),
            "max_open_rel_diff_pct": round(max_open_diff * 100.0, 4),
        }
    print("[COVERAGE]", json.dumps(cov_report, ensure_ascii=False), flush=True)

    specs = get_specs()
    track_res: dict[str, dict[str, Any]] = {"L2_Inst": {}, "L1_LowOpen": {}}
    track_cands: dict[str, dict[str, pd.DataFrame]] = {"L2_Inst": {}, "L1_LowOpen": {}}
    track_specs: dict[str, dict[str, dict[str, Any]]] = {"L2_Inst": {}, "L1_LowOpen": {}}

    for lname, df_leg in [("L2_Inst", l2_df), ("L1_LowOpen", l1_df)]:
        leg_specs = list(specs)
        if lname == "L1_LowOpen":
            leg_specs.insert(1, ("E0b_L1_V11Hybrid", {"mode": "E0_Hybrid_L1"}))
        for nm, sp in leg_specs:
            ev = eval_leg_spec(df_leg, lname, d, d20, bars_map, adjc, all_dts, sp, fill_mode="next_open")
            track_cands[lname][nm] = ev.pop("cands_df")
            track_res[lname][nm] = ev
            track_specs[lname][nm] = sp

        # Check E4: combine ONLY individual family winners that strictly beat E0_Base_CloseZTRide in 2025 DEV (calmar & nav)
        b_dev = track_res[lname]["E0_Base_CloseZTRide"]["dev_2025"]
        fams = {}
        for fam_prefix in ("E1", "E2", "E3"):
            best_fam_nm, best_fam_cal = None, b_dev["calmar"]
            for nm, sp in leg_specs:
                if nm.startswith(fam_prefix):
                    ev_d = track_res[lname][nm]["dev_2025"]
                    if (ev_d["calmar"] > best_fam_cal) and (ev_d["nav"] >= b_dev["nav"]) and (ev_d["avg_30bps_pct"] >= b_dev["avg_30bps_pct"]):
                        best_fam_nm, best_fam_cal = nm, ev_d["calmar"]
            if best_fam_nm:
                fams[fam_prefix] = (best_fam_nm, track_specs[lname][best_fam_nm])
        if len(fams) >= 2:
            e4_sp: dict[str, Any] = {"mode": "E4"}
            for _, (_, fsp) in fams.items():
                for k, v in fsp.items():
                    if k != "mode":
                        e4_sp[k] = v
            ev4 = eval_leg_spec(df_leg, lname, d, d20, bars_map, adjc, all_dts, e4_sp, fill_mode="next_open")
            track_cands[lname]["E4_Combined_BestDEV"] = ev4.pop("cands_df")
            track_res[lname]["E4_Combined_BestDEV"] = ev4
            track_specs[lname]["E4_Combined_BestDEV"] = e4_sp

        rows_tbl = [_fmt_ev(nm, track_res[lname][nm]) for nm in track_res[lname]]
        print(f"\n=== {lname} INDEPENDENT 5m EXIT AUDIT (next_open causal) ===", flush=True)
        print(pd.DataFrame(rows_tbl).drop(columns=["trig_dev", "trig_oos"]).to_string(index=False), flush=True)

    # Save raw intermediate results first
    (CACHE_DIR / "audit_results.json").write_text(json.dumps({
        "pit_info": pit_info, "coverage": cov_report,
        "track_res": track_res, "track_specs": track_specs,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE stage1] elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
