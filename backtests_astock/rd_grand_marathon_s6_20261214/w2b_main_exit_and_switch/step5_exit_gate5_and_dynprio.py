#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step5_exit_gate5_and_dynprio.py — Gate 5 exit ablations + Task 3 dynamic priority & weight stress test."""
from __future__ import annotations

import json
import os
import pickle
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

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
W3_DIR = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration"
S5_DIR = SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214"
MARATHON = SIM / "backtests_astock/rd_s44_marathon_20261209"
WAVE3C = MARATHON / "wave3c_exit_and_interaction_audit"
WAVE5B = MARATHON / "wave5b_forward_mirror_audit"
JW_DIR = SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit"
LINE23 = SIM / "backtests_astock/rd_tgb_top10_3lines_20261211/line23_atomic_inject_replace"
RELAY = SIM / "backtests_astock/rd_cross_ladder_relay_20261214"

for _p in (W3_DIR, S5_DIR / "tier3", S5_DIR / "regime_prio", S5_DIR / "gate5_s5", WAVE3C, WAVE5B, JW_DIR, LINE23, RELAY, RELAY / "gate5_critic", OUT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _w3_joint_eval as w3j  # noqa: E402
import _w3c_lib as w3c  # noqa: E402
import _rp_common as rpc  # noqa: E402
import _rp_eval_fast as rpe  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _jw_eval as jwe  # noqa: E402
from _atomic_common import calc_120bps_daily_nav  # noqa: E402
import step4_exit_tree_audit as s4e  # noqa: E402
import _relay_sim as rsim  # noqa: E402
import _relay_mtm_lib as rmtm  # noqa: E402


def _eval_win(r_res: dict[str, Any], lo: str, hi: str) -> dict[str, Any]:
    m = fe.calc_full_d15_metrics(r_res["dr"], r_res["dr"], r_res["c300"], r_res["tdf"], r_res["cal"], lo, hi)
    nav120, mdd120 = calc_120bps_daily_nav(r_res, lo, hi)
    return {
        "n": int(m["n"]), "wr%": round(float(m["wr%"]), 1),
        "nav80x": round(float(m["nav_80x"]), 2), "nav120x": round(float(nav120), 2),
        "mdd80%": round(float(m["mdd%"]), 2), "mdd120%": round(float(mdd120), 2),
        "ex300_80x": round(float(m["geo_ex300_x"]), 2),
    }


def _apply_custom_2to3_guard(row: dict[str, Any], dc: dict[str, Any], lu_5m: dict, cal_set: set[str], fl_thr: float) -> dict[str, Any]:
    bd, ed_nat, eh_nat = str(row["buy_date"])[:10], str(row["exit_date"])[:10], int(row["exit_hhmm"])
    c6 = str(row["code6"]).zfill(6)
    segs = json.loads(row["mtm_pairs_json"]) if isinstance(row["mtm_pairs_json"], str) else list(row["mtm_pairs_json"])
    if dc is None or bd not in dc["d2i"] or ed_nat not in dc["d2i"] or not segs:
        return row
    b0, e_nat = dc["d2i"][bd], dc["d2i"][ed_nat]
    buy_adj = float(dc["ao"][b0]) if int(row["buy_hhmm"]) <= 925 else float(dc["ac"][b0]) / float(segs[0][1])
    for k in range(b0 + 1, e_nat + 1):
        nat_here = (k == e_nat)
        if nat_here and eh_nat <= 925:
            break
        arr = lu_5m.get((c6, dc["dates"][k]))
        if arr is None or len(arr) < 4:
            continue
        ok, dt_p = float(dc["open"][k]), float(dc["dt_px"][k])
        pc_k = s4e._pre_c(dc, k)
        zt_k = round(pc_k * 1.10, 2)
        pk = ok
        for bi in range(len(arr) - 1):
            hh, bh, bc = int(arr[bi, 0]), float(arr[bi, 2]), float(arr[bi, 4])
            if bh > pk:
                pk = bh
            if bh <= dt_p + 0.005:
                continue
            if hh >= 1345 and bc < zt_k - 0.01 and pc_k > 0 and pk >= pc_k * 1.085 and bc <= pc_k * (1.0 + fl_thr):
                for bj in range(bi + 1, len(arr)):
                    if float(arr[bj, 1]) > dt_p + 0.005:
                        ex_hh = int(arr[bj, 0])
                        if (not nat_here) or (ex_hh <= eh_nat):
                            nr, pairs = s4e._build_mtm(dc, b0, buy_adj, k, float(arr[bj, 1]), 0.0080, cal_set)
                            return {**row, "exit_date": dc["dates"][k], "exit_hhmm": ex_hh, "net_ret": nr, "mtm_pairs_json": json.dumps(pairs)}
                        break
                break
    return row


def _apply_l2_weak_open(row: dict[str, Any], dc: dict[str, Any], cal_set: set[str], thr: float) -> dict[str, Any]:
    bd, ed_nat, eh_nat = str(row["buy_date"])[:10], str(row["exit_date"])[:10], int(row["exit_hhmm"])
    segs = json.loads(row["mtm_pairs_json"]) if isinstance(row["mtm_pairs_json"], str) else list(row["mtm_pairs_json"])
    if dc is None or bd not in dc["d2i"] or ed_nat not in dc["d2i"] or not segs:
        return row
    b0, e_nat = dc["d2i"][bd], dc["d2i"][ed_nat]
    if bool(dc["is_zt"][b0]) or b0 + 1 > e_nat:
        return row
    k1 = b0 + 1
    pc1, o1, dt1 = s4e._pre_c(dc, k1), float(dc["open"][k1]), float(dc["dt_px"][k1])
    if pc1 > 0 and (o1 / pc1 - 1.0) < thr and o1 > dt1 + 0.005:
        buy_adj = float(dc["ao"][b0]) if int(row["buy_hhmm"]) <= 925 else float(dc["ac"][b0]) / float(segs[0][1])
        nr, pairs = s4e._build_mtm(dc, b0, buy_adj, k1, o1, 0.0080, cal_set)
        return {**row, "exit_date": dc["dates"][k1], "exit_hhmm": 925, "net_ret": nr, "mtm_pairs_json": json.dumps(pairs)}
    return row


def run_gate5_exit_suite(ctx: dict[str, Any], px_map: dict, lu_5m: dict, sh_map: dict, sz_map: dict, resets_map: dict) -> pd.DataFrame:
    cache, base = ctx["cache"], ctx["base"]
    rp, prev_all = base["raw_pit"], base["prev_all"]
    all_dts = sorted(set(cache["cal_h"]) | set(cache["cal_l"]))
    amt_t1_by_dt = {d: float(rp["mkt_amt_t"].get(prev_all.get(d, ""), np.nan)) for d in all_dts}
    rk_base = rpe.make_regime_rank_fn(amt_t1_by_dt, rpc.S45_PRIO_DEFAULT, rpc.S45_SUB_DEFAULT, [], True)
    cal_set = set(px_map.get("000001", {}).get("dates", [])) | set(all_dts)

    # Restore 1to2 baseline without S1c using relay_master.pkl
    pkg = pickle.load(open(RELAY / "_cache/relay_master.pkl", "rb"))
    df12_lu = {(str(r["dt"])[:10], str(r["c6"]).zfill(6)): r for r in pkg["df12"].to_dict("records")}

    def _run_case(tag: str, mod_fn: Any) -> dict[str, Any]:
        v2, v3 = mod_fn(cache["v2_p13"].copy()), mod_fn(cache["v3_clean"].copy())
        r2 = fe.run_daybyday_forward_mirror(base["assets"], v2, rk_base, cache["cal_h"], prev_all, rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
        r3 = fe.run_daybyday_forward_mirror(base["assets"], v3, rk_base, cache["cal_l"], prev_all, rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=False, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])
        lk2 = jwe._strip_luck_joint(base["assets"], cache["v2_p13"], cache["r2_p13"]["tdf"], v2, r2["tdf"], rk_base, cache["cal_h"], prev_all, rp["hs300_map"], base["zdjk_fn"], False, False, rp["mkt_amt_t"], rp["ice_3d_max"], False)
        lk3 = jwe._strip_luck_joint(base["assets"], cache["v3_clean"], cache["r3_clean"]["tdf"], v3, r3["tdf"], rk_base, cache["cal_l"], prev_all, rp["hs300_map"], base["zdjk_fn"], True, False, rp["mkt_amt_t"], rp["ice_3d_max"], True)
        hi_l = cache["cal_l"][-1]
        m2, p2, p3, p4, m3 = _eval_win(r2, "2021-11-16", "2024-12-31"), _eval_win(r3, "2025-02-13", "2025-12-31"), _eval_win(r3, "2026-01-01", hi_l), _eval_win(r3, "2026-07-01", hi_l), _eval_win(r3, "2025-02-13", hi_l)
        return {
            "tag": tag, "M2_80x": m2["nav80x"], "M2_mdd": m2["mdd80%"], "M2_stC": lk2["stripCasc_80x"], "M2_dr": lk2["drop_n"], "M2_ca": lk2["casc_n"],
            "P2_80x": p2["nav80x"], "P3_80x": p3["nav80x"], "P4_80x": p4["nav80x"],
            "M3_80x": m3["nav80x"], "M3_120x": m3["nav120x"], "M3_mdd": m3["mdd80%"], "M3_ex300": m3["ex300_80x"],
            "M3_stC": lk3["stripCasc_80x"], "M3_st1": lk3["stripTop1_80x"], "M3_dr": lk3["drop_n"], "M3_ca": lk3["casc_n"],
        }

    def _drop_s1c(df: pd.DataFrame) -> pd.DataFrame:
        recs = []
        for r in df.to_dict("records"):
            if str(r["sid"]) == "s_1to2" and not bool(r.get("is_untrig", False)):
                key = (str(r["buy_date"])[:10], str(r["code6"]).zfill(6))
                rr = df12_lu.get(key)
                if rr is not None and bool(rr.get("t0_is_zt", False)):
                    rb = rsim.sim_10cm_with_relay(rr, "1to2", pkg, None, fee_rt=0.0080)
                    if abs(rb["net_ret"] - float(r["net_ret"])) > 1e-5:
                        dc = px_map.get(key[1])
                        if dc and key[0] in dc["d2i"] and str(rb["exit_dt"])[:10] in dc["d2i"]:
                            r["exit_date"], r["exit_hhmm"], r["net_ret"] = str(rb["exit_dt"])[:10], int(rb["exit_hhmm"]), float(rb["net_ret"])
                            r["mtm_pairs_json"] = json.dumps([[str(ds)[:10], float(m)] for ds, m in rb["mtm_pairs"]])
            recs.append(r)
        return pd.DataFrame(recs)

    def _mod_2to3(fl: float):
        def _fn(df: pd.DataFrame) -> pd.DataFrame:
            recs = [(_apply_custom_2to3_guard(r, px_map.get(str(r["code6"]).zfill(6)), lu_5m, cal_set, fl) if (r["sid"] == "s_2to3" and not bool(r.get("is_untrig", False))) else r) for r in df.to_dict("records")]
            return pd.DataFrame(recs)
        return _fn

    def _mod_l2(thr: float):
        def _fn(df: pd.DataFrame) -> pd.DataFrame:
            recs = [(_apply_l2_weak_open(r, px_map.get(str(r["code6"]).zfill(6)), cal_set, thr) if (r["sid"] == "s_20cm_l2_inst" and not bool(r.get("is_untrig", False))) else r) for r in df.to_dict("records")]
            return pd.DataFrame(recs)
        return _fn

    def _mod_high_dev95(ge13_only: bool):
        def _fn(df: pd.DataFrame) -> pd.DataFrame:
            recs = []
            for r in df.to_dict("records"):
                bd = str(r["buy_date"])[:10]
                amt_ok = (not ge13_only) or (float(rp["mkt_amt_t"].get(prev_all.get(bd, ""), 0.0)) >= 1.3)
                if r["sid"] == "s_high" and not bool(r.get("is_untrig", False)) and amt_ok:
                    r = s4e.sim_exit_variant_row(r, px_map.get(str(r["code6"]).zfill(6)), lu_5m, {}, sh_map, sz_map, resets_map, cal_set, "DEV95", 0.0080)
                recs.append(r)
            return pd.DataFrame(recs)
        return _fn

    cases = [
        ("00_S5_CLEAN_BASE", lambda d: d),
        ("1to2_DROP_S1c_ABL", _drop_s1c),
        ("2to3_1345_FL70", _mod_2to3(0.070)),
        ("2to3_1345_FL75", _mod_2to3(0.075)),
        ("2to3_1345_FL80", _mod_2to3(0.080)),
        ("L2_WEAK_OPEN_M25", _mod_l2(-0.025)),
        ("L2_WEAK_OPEN_M30", _mod_l2(-0.030)),
        ("L2_WEAK_OPEN_M35", _mod_l2(-0.035)),
        ("L2_WEAK_OPEN_M40", _mod_l2(-0.040)),
        ("HIGH_DEV95_ALL", _mod_high_dev95(False)),
        ("HIGH_DEV95_GE13T", _mod_high_dev95(True)),
    ]
    return pd.DataFrame([_run_case(t, fn) for t, fn in cases])


def _sp_ov(a: float, b: float, c: float) -> dict[str, float]:
    return {"s_20cm_l4_v11": a, "s_20cm_l2_inst": b, "s_20cm_l1_lowopen": c}


def _pm_ov(ov: dict[str, float]) -> dict[str, float]:
    d = dict(rpc.S45_PRIO_DEFAULT)
    d.update(ov)
    return d


def run_task3_suite(ctx: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cache, base = ctx["cache"], ctx["base"]
    rp, prev_all = base["raw_pit"], base["prev_all"]
    v2, v3 = cache["v2_p13"], cache["v3_clean"]
    all_dts = sorted(set(cache["cal_h"]) | set(cache["cal_l"]))
    amt_t1_by_dt = {d: float(rp["mkt_amt_t"].get(prev_all.get(d, ""), np.nan)) for d in all_dts}

    # 1. Per-strategy expectancy ranking IS (21-25) vs 2026 OOS across 4 buckets
    pool = pd.concat([v2, v3], ignore_index=True)
    pool = pool[~pool["is_untrig"].fillna(False)].copy()
    pool["buy_date"] = pool["buy_date"].astype(str).str[:10]
    pool["amt_t1_T"] = [amt_t1_by_dt.get(bd, np.nan) for bd in pool["buy_date"]]
    b4_defs = [("B1_lt1.3T", -1e9, 1.3), ("B2_1.3_1.7T", 1.3, 1.7), ("B3_1.7_2.0T", 1.7, 2.0), ("B4_ge2.0T", 2.0, 1e9)]
    rk_rows, corr_rows = [], []
    for bnm, blo, bhi in b4_defs:
        pb = pool[(pool["amt_t1_T"] >= blo) & (pool["amt_t1_T"] < bhi)]
        p_is = pb[pb["buy_date"] <= "2025-12-31"]
        p_oos = pb[pb["buy_date"] >= "2026-01-01"]
        is_m = p_is.groupby("sid")["net_ret"].agg(["count", "mean"]).rename(columns={"count": "is_n", "mean": "is_avg"})
        oos_m = p_oos.groupby("sid")["net_ret"].agg(["count", "mean"]).rename(columns={"count": "oos_n", "mean": "oos_avg"})
        j = is_m.join(oos_m, how="outer").reset_index()
        j["bucket"] = bnm
        j["is_avg%"] = (j["is_avg"] * 100).round(2)
        j["oos_avg%"] = (j["oos_avg"] * 100).round(2)
        both = j.dropna(subset=["is_avg", "oos_avg"])
        both_ge3 = both[(both["is_n"] >= 3) & (both["oos_n"] >= 3)]
        rho_all = float(both["is_avg"].corr(both["oos_avg"], method="spearman")) if len(both) >= 3 else np.nan
        rho_ge3 = float(both_ge3["is_avg"].corr(both_ge3["oos_avg"], method="spearman")) if len(both_ge3) >= 3 else np.nan
        corr_rows.append({"bucket": bnm, "n_strats_both": int(len(both)), "n_strats_ge3": int(len(both_ge3)), "spearman_all": round(rho_all, 3) if np.isfinite(rho_all) else np.nan, "spearman_ge3": round(rho_ge3, 3) if np.isfinite(rho_ge3) else np.nan})
        rk_rows.append(j)
    rk_df = pd.concat(rk_rows, ignore_index=True)

    # 2. Dynamic priority & dynamic weight stress test on exact S5.0
    pm_def, sp_def = rpc.S45_PRIO_DEFAULT, rpc.S45_SUB_DEFAULT
    rk_def = rpe.make_regime_rank_fn(amt_t1_by_dt, pm_def, sp_def, [], True)
    ref_r2, ref_r3 = cache["r2_p13"], cache["r3_clean"]

    prio_cases = [
        ("P0_S5_DEFAULT", [], True),
        ("P_5BAN_P125", [(-1e9, 1e9, _pm_ov({"s_5ban": 12.5}), None, True)], True),
        ("INTRA20_L4_L1_L2", [(-1e9, 1e9, None, _sp_ov(1, 3, 2), True)], True),
        ("INTRA20_L1_L4_L2", [(-1e9, 1e9, None, _sp_ov(2, 3, 1), True)], True),
        ("INTRA20_L2_L4_L1", [(-1e9, 1e9, None, _sp_ov(2, 1, 3), True)], True),
        ("INTRA20_L1_GE17T", [(1.7, 1e9, None, _sp_ov(2, 3, 1), True)], True),
        ("MAIN10_SH_GT_34_LT13T", [(-1e9, 1.3, _pm_ov({"s_high": 1.0, "s_3to4": 2.0}), None, True)], True),
        ("MAIN10_12_GT_23_GE17T", [(1.7, 1e9, _pm_ov({"s_1to2": 3.5}), None, False)], True),
        ("MAIN10_23_GT_SH_GE20T", [(2.0, 1e9, _pm_ov({"s_2to3": 1.5}), None, True)], True),
        ("CROSS_L4_GT_12_LT13T", [(-1e9, 1.3, _pm_ov({"s_20cm_l4_v11": 4.8}), None, True)], True),
        ("FLAT_NO_PHASE", [], False),
    ]

    st_rows = []
    hi_l = cache["cal_l"][-1]
    for tag, rules, dph in prio_cases:
        rk = rpe.make_regime_rank_fn(amt_t1_by_dt, pm_def, sp_def, rules, dph)
        r2 = fe.run_daybyday_forward_mirror(base["assets"], v2, rk, cache["cal_h"], prev_all, rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
        r3 = fe.run_daybyday_forward_mirror(base["assets"], v3, rk, cache["cal_l"], prev_all, rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=False, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])
        lk2 = jwe._strip_luck_joint(base["assets"], v2, ref_r2["tdf"], v2, r2["tdf"], rk, cache["cal_h"], prev_all, rp["hs300_map"], base["zdjk_fn"], False, False, rp["mkt_amt_t"], rp["ice_3d_max"], False)
        lk3 = jwe._strip_luck_joint(base["assets"], v3, ref_r3["tdf"], v3, r3["tdf"], rk, cache["cal_l"], prev_all, rp["hs300_map"], base["zdjk_fn"], True, False, rp["mkt_amt_t"], rp["ice_3d_max"], True)
        m2, p2, p3, p4, m3 = _eval_win(r2, "2021-11-16", "2024-12-31"), _eval_win(r3, "2025-02-13", "2025-12-31"), _eval_win(r3, "2026-01-01", hi_l), _eval_win(r3, "2026-07-01", hi_l), _eval_win(r3, "2025-02-13", hi_l)
        st_rows.append({
            "kind": "PRIORITY", "tag": tag,
            "M2_80x": m2["nav80x"], "M2_mdd": m2["mdd80%"], "M2_stC": lk2["stripCasc_80x"], "M2_sw": lk2["swap_n"], "M2_ca": lk2["casc_n"],
            "P2_80x": p2["nav80x"], "P3_80x": p3["nav80x"], "P4_80x": p4["nav80x"],
            "M3_80x": m3["nav80x"], "M3_120x": m3["nav120x"], "M3_mdd": m3["mdd80%"], "M3_ex300": m3["ex300_80x"],
            "M3_stC": lk3["stripCasc_80x"], "M3_st1": lk3["stripTop1_80x"], "M3_sw": lk3["swap_n"], "M3_ca": lk3["casc_n"],
        })

    # 3. Dynamic position-weight scaling stress test (fractional sizing on weak liquidity buckets / strategies)
    w_cases = [
        ("W_LT13T_050", lambda bd, sid, amt: 0.5 if amt < 1.3 else 1.0),
        ("W_LT13T_075", lambda bd, sid, amt: 0.75 if amt < 1.3 else 1.0),
        ("W_17_20_075", lambda bd, sid, amt: 0.75 if (1.7 <= amt < 2.0) else 1.0),
        ("W_20CM_050", lambda bd, sid, amt: 0.5 if sid.startswith("s_20cm_") else 1.0),
        ("W_L2_LT13T_00", lambda bd, sid, amt: 0.0 if (sid == "s_20cm_l2_inst" and amt < 1.3) else 1.0),
    ]
    for tag, wfn in w_cases:
        # Run fresh forward mirror so taken_raw has mtm_segs
        r2_f = fe.run_daybyday_forward_mirror(base["assets"], v2, rk_def, cache["cal_h"], prev_all, rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
        r3_f = fe.run_daybyday_forward_mirror(base["assets"], v3, rk_def, cache["cal_l"], prev_all, rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=False, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])

        def _apply_w(rf: dict[str, Any]) -> dict[str, Any]:
            T = len(rf["cal"])
            dm = np.ones(T, dtype=float)
            tdf_n = rf["tdf"].copy()
            new_rets = []
            for rec, tr in zip(rf["taken_raw"], tdf_n.itertuples(index=False)):
                bd = str(rec["buy_date"])[:10]
                w = float(wfn(bd, str(rec["sid"]), float(amt_t1_by_dt.get(bd, 1.5))))
                for i_t, m in rec["mtm_segs"]:
                    if 0 <= i_t < T:
                        dm[i_t] *= (1.0 + w * (float(m) - 1.0))
                new_rets.append(float(np.prod([1.0 + w * (float(m) - 1.0) for _, m in rec["mtm_segs"]]) - 1.0))
            tdf_n["net_ret"] = new_rets
            return {**rf, "dr": dm - 1.0, "tdf": tdf_n}

        r2w, r3w = _apply_w(r2_f), _apply_w(r3_f)
        m2, p2, p3, p4, m3 = _eval_win(r2w, "2021-11-16", "2024-12-31"), _eval_win(r3w, "2025-02-13", "2025-12-31"), _eval_win(r3w, "2026-01-01", hi_l), _eval_win(r3w, "2026-07-01", hi_l), _eval_win(r3w, "2025-02-13", hi_l)
        st_rows.append({
            "kind": "WEIGHT", "tag": tag,
            "M2_80x": m2["nav80x"], "M2_mdd": m2["mdd80%"], "M2_stC": m2["nav80x"], "M2_sw": 0, "M2_ca": 0,
            "P2_80x": p2["nav80x"], "P3_80x": p3["nav80x"], "P4_80x": p4["nav80x"],
            "M3_80x": m3["nav80x"], "M3_120x": m3["nav120x"], "M3_mdd": m3["mdd80%"], "M3_ex300": m3["ex300_80x"],
            "M3_stC": m3["nav80x"], "M3_st1": m3["nav80x"], "M3_sw": 0, "M3_ca": 0,
        })

    return rk_df, pd.DataFrame(corr_rows), pd.DataFrame(st_rows)


if __name__ == "__main__":
    t0 = time.time()
    ctx = w3j.load_track1_fast_ctx()
    base = ctx["base"]
    px_b = pickle.load(open(SIM / "backtests_astock/rd_high_dragon_playbooks_20261209/_cache/hd_px_dict.pkl", "rb"))
    px_map = w3c.build_unified_px_map(base["assets"], px_b)
    sh_map, sz_map = px_b["sh_map"], px_b["sz_map"]
    resets_map = w3c.load_severe_resets_map()
    pool_all = pd.concat([ctx["cache"]["v2_p13"], ctx["cache"]["v3_clean"]], ignore_index=True)
    need_codes = set(pool_all["code6"].astype(str).str.zfill(6))
    lu_5m = w3c.load_unified_5m_bars(base["assets"], need_codes)

    g5_ex = run_gate5_exit_suite(ctx, px_map, lu_5m, sh_map, sz_map, resets_map)
    g5_ex.to_csv(OUT_DIR / "gate5_exit_upgrades.csv", index=False)

    rk_df, corr_df, st_df = run_task3_suite(ctx)
    rk_df.to_csv(OUT_DIR / "dynprio_expectancy_is_vs_oos.csv", index=False)
    corr_df.to_csv(OUT_DIR / "dynprio_spearman_is_vs_oos.csv", index=False)
    st_df.to_csv(OUT_DIR / "dynprio_stress_results.csv", index=False)

    print(f"[STEP5 DONE in {time.time()-t0:.1f}s]")
    print("\n=== GATE 5 EXIT UPGRADES & ABLATIONS ===")
    print(g5_ex.to_string(index=False))
    print("\n=== TASK 3 SPEARMAN IS (21-25) vs 2026 OOS ===")
    print(corr_df.to_string(index=False))
    print("\n=== TASK 3 DYNAMIC PRIO & WEIGHT STRESS ===")
    print(st_df.to_string(index=False))
