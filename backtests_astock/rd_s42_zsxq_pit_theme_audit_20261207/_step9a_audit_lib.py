#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_step9a_audit_lib.py — Helpers for 5Y/2Y 20cm Board-Factor (688 vs 300) Audit."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

AUDIT_DIR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
S41_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
U31_DIR = SIM / "backtests_astock/rd_20cm_unified_3in1_amp_20261204"
PB20_DIR = SIM / "backtests_astock/rd_20cm_sector_playbooks_20261204"
for _p in (AUDIT_DIR, S41_DIR, YF_DIR, U31_DIR, PB20_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _u31_sim_lib as sl_u  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
import step3b_part2_sim as s3b  # noqa: E402

EPOCHS_5Y = [
    ("FULL_5Y", "2021-01-04", "2026-12-03"),
    ("Y21_24", "2021-01-04", "2024-12-31"),
    ("Y2025", "2025-01-01", "2025-12-31"),
    ("DEV_2025", "2025-02-14", "2025-12-31"),
    ("Y2026", "2026-01-01", "2026-12-03"),
    ("LAST_2Y", "2025-02-14", "2026-12-03"),
]

S42_SLICES_5Y = [
    ("FULL_5Y", "2021-11-16", "2026-12-03"),
    ("Y21_24", "2021-11-16", "2024-12-31"),
    ("Y2025", "2025-01-01", "2025-12-31"),
    ("DEV_2025", "2025-02-14", "2025-12-31"),
    ("Y2026", "2026-01-01", "2026-12-03"),
    ("LAST_2Y", "2025-02-14", "2026-12-03"),
]


def calc_metrics_80(r30: np.ndarray, r80: np.ndarray) -> dict[str, Any]:
    r30 = np.asarray(r30, dtype=float)
    r80 = np.asarray(r80, dtype=float)
    n = int(len(r80))
    if n == 0:
        return {
            "n": 0, "wr30_pct": 0.0, "wr80_pct": 0.0,
            "avg30_pct": 0.0, "avg80_pct": 0.0, "nav30": 1.0, "nav80": 1.0,
            "mdd30_pct": 0.0, "mdd80_pct": 0.0,
            "ex2_n": 0, "ex2_wr80_pct": 0.0, "ex2_avg80_pct": 0.0, "ex2_nav80": 1.0,
        }

    def _mdd(r: np.ndarray) -> float:
        eq = np.concatenate([[1.0], np.cumprod(1.0 + r)])
        pk = np.maximum.accumulate(eq)
        return round(float(-np.min(eq / pk - 1.0) * 100.0), 2)

    idx_ex2 = np.argsort(r80)[:-2] if n > 2 else np.array([], dtype=int)
    r80_e = r80[idx_ex2] if len(idx_ex2) else np.array([], dtype=float)
    return {
        "n": n,
        "wr30_pct": round(float(np.mean(r30 > 0) * 100.0), 2),
        "wr80_pct": round(float(np.mean(r80 > 0) * 100.0), 2),
        "avg30_pct": round(float(np.mean(r30) * 100.0), 2),
        "avg80_pct": round(float(np.mean(r80) * 100.0), 2),
        "nav30": round(float(np.prod(1.0 + r30)), 4),
        "nav80": round(float(np.prod(1.0 + r80)), 4),
        "mdd30_pct": _mdd(r30),
        "mdd80_pct": _mdd(r80),
        "ex2_n": int(len(r80_e)),
        "ex2_wr80_pct": round(float(np.mean(r80_e > 0) * 100.0), 2) if len(r80_e) else 0.0,
        "ex2_avg80_pct": round(float(np.mean(r80_e) * 100.0), 2) if len(r80_e) else 0.0,
        "ex2_nav80": round(float(np.prod(1.0 + r80_e)), 4) if len(r80_e) else 1.0,
    }


def eval_cands_epochs(
    cands: pd.DataFrame,
    p7c: dict[str, Any],
    epochs: list[tuple[str, str, str]] = EPOCHS_5Y,
    keep_picked: bool = False,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for ep, lo, hi in epochs:
        cal = [d for d in p7c["all_dts"] if lo <= d <= hi]
        cs = cands[(cands["dt"] >= lo) & (cands["dt"] <= hi)].copy()
        r30 = sl_u.simulate_unified_slots(cs, cal, p7c["adjc"], p7c["csi300"], p7c["csi1000"], n_slots=1, fee_bps=30.0, mode="fifo")
        r80 = sl_u.simulate_unified_slots(cs, cal, p7c["adjc"], p7c["csi300"], p7c["csi1000"], n_slots=1, fee_bps=80.0, mode="fifo")
        pk30, pk80 = r30["picked_df"], r80["picked_df"]
        arr30 = pk30["net_ret"].to_numpy(float) if not pk30.empty else np.array([], float)
        arr80 = pk80["net_ret"].to_numpy(float) if not pk80.empty else np.array([], float)
        ex2 = calc_metrics_80(arr30, arr80)
        rec = {
            "n": int(r30["n"]),
            "wr30_pct": float(r30["wr_pct"]), "wr80_pct": float(r80["wr_pct"]),
            "avg30_pct": float(r30["mean_pct"]), "avg80_pct": float(r80["mean_pct"]),
            "nav30": float(r30["nav"]), "nav80": float(r80["nav"]),
            "mdd30_pct": float(r30["mdd_pct"]), "mdd80_pct": float(r80["mdd_pct"]),
            "csi300_ex30_pp": float(r30["csi300_excess_pp"]),
            "csi300_ex80_pp": float(r80["csi300_excess_pp"]),
            "ex2_n": ex2["ex2_n"], "ex2_wr80_pct": ex2["ex2_wr80_pct"],
            "ex2_avg80_pct": ex2["ex2_avg80_pct"], "ex2_nav80": ex2["ex2_nav80"],
        }
        if keep_picked:
            rec["_picked30"] = pk30
            rec["_picked80"] = pk80
        out[ep] = rec
    return out


def build_1leg_cands(
    df: pd.DataFrame, sc_arr: np.ndarray, km_arr: np.ndarray, leg: str, thr: float = 70.0,
) -> pd.DataFrame:
    mask = km_arr & (sc_arr >= thr) & df["ret_use"].notna()
    sub = df.loc[mask].copy()
    if sub.empty:
        return pd.DataFrame(columns=["dt", "exit_dt", "hhmm", "c6", "name", "ret_gross", "score", "tie_bps", "buy_ao", "leg"])
    sub["__sc"] = sc_arr[mask]
    cands = pd.DataFrame({
        "dt": sub["dt"].astype(str).str[:10],
        "exit_dt": sub["ed_use"].astype(str).str[:10],
        "hhmm": 925,
        "c6": sub["c6"].astype(str).str.zfill(6),
        "name": sub["name"].astype(str),
        "ret_gross": (1.0 + sub["ret_use"].astype(float)) / 0.997 - 1.0,
        "score": sub["__sc"].astype(float),
        "tie_bps": sub["tie_bps"].astype(float),
        "buy_ao": sub["adj_open"].astype(float),
        "leg": leg,
    }).sort_values(["dt", "c6", "score", "tie_bps"], ascending=[True, True, False, False], kind="mergesort")
    return cands.drop_duplicates(["dt", "c6"], keep="first").reset_index(drop=True)


def build_merged_cands(parts: list[tuple[pd.DataFrame, np.ndarray, np.ndarray, str]], thr: float = 70.0) -> pd.DataFrame:
    frames = [build_1leg_cands(df, sc, km, leg, thr=thr) for df, sc, km, leg in parts]
    uni = pd.concat(frames, ignore_index=True)
    if uni.empty:
        return uni
    uni = uni.sort_values(["dt", "c6", "score", "tie_bps"], ascending=[True, True, False, False], kind="mergesort")
    return uni.drop_duplicates(["dt", "c6"], keep="first").reset_index(drop=True)


def build_s42_20cm_records(
    parts: list[tuple[str, str, str, str, pd.DataFrame, np.ndarray, np.ndarray]],
    exits_cache: dict[tuple[str, str, str], dict[str, Any]],
    thr: float = 70.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build exact 030 & 080 S4.2 records across L4/L2/L1, deduped on (buy_date, code6) by score DESC."""
    raw_rows = []
    for leg_key, sid, strat, tier, df, sc_arr, km_arr in parts:
        m = km_arr & (sc_arr >= thr) & df["ret_use"].notna()
        sub = df.loc[m, ["dt", "c6", "name", "tie_bps"]].copy()
        sub["sc_use"] = sc_arr[m]
        for r in sub.itertuples(index=False):
            dt_s = str(r.dt)[:10]
            c6 = str(r.c6).zfill(6)
            ex = exits_cache.get((leg_key, dt_s, c6))
            if ex is None:
                continue
            raw_rows.append({
                "leg_key": leg_key, "sid": sid, "strategy": strat, "tier": tier,
                "buy_date": dt_s, "code6": c6, "name": str(r.name),
                "score": float(r.sc_use), "tie_amt_bps": float(r.tie_bps), "ex": ex,
            })
    if not raw_rows:
        return pd.DataFrame(), pd.DataFrame()
    rdf = pd.DataFrame(raw_rows).sort_values(
        ["buy_date", "code6", "score", "tie_amt_bps"], ascending=[True, True, False, False], kind="mergesort"
    ).drop_duplicates(["buy_date", "code6"], keep="first")

    r30, r80 = [], []
    for row in rdf.itertuples(index=False):
        ex = row.ex
        base = {
            "buy_date": row.buy_date, "buy_hhmm": 925, "code6": row.code6, "name": row.name,
            "strategy": row.strategy, "sid": row.sid, "tier": row.tier,
            "score": row.score, "is_untrig": False, "tie_amt_bps": row.tie_amt_bps,
        }
        r30.append({**base, "exit_date": ex["ed30"], "exit_hhmm": ex["eh30"], "net_ret": ex["ret30"], "mtm_pairs_json": ex["mtm30"]})
        r80.append({**base, "exit_date": ex["ed80"], "exit_hhmm": ex["eh80"], "net_ret": ex["ret80"], "mtm_pairs_json": ex["mtm80"]})
    return pd.DataFrame(r30), pd.DataFrame(r80)


def slice_s42_sim(sim_res: dict[str, Any], slices: list[tuple[str, str, str]]) -> dict[str, Any]:
    cal_arr = sim_res["cal"]
    dr = sim_res["dr"]
    c300 = sim_res["c300"]
    tdf = sim_res["tdf"]
    out: dict[str, Any] = {}
    for ep, lo, hi in slices:
        cm = (cal_arr >= lo) & (cal_arr <= hi)
        s_dr = dr[cm]
        s_c3 = c300[cm]
        nav = round(float(np.prod(1.0 + s_dr)), 4) if len(s_dr) else 1.0
        c3_nav = round(float(np.prod(1.0 + s_c3)), 4) if len(s_c3) else 1.0
        cv = np.cumprod(1.0 + s_dr) if len(s_dr) else np.array([1.0])
        pk = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
        mdd = round(float(np.max((pk - cv) / np.maximum(pk, 1e-12)) * 100.0), 2) if len(cv) else 0.0
        st = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)] if not tdf.empty else tdf
        arr = st["net_ret"].to_numpy(float) if not st.empty else np.array([], float)
        sc = st["sid"].value_counts().to_dict() if not st.empty else {}
        out[ep] = {
            "n": int(len(arr)),
            "wr_pct": round(float(np.mean(arr > 0) * 100.0), 2) if len(arr) else 0.0,
            "mean_pct": round(float(np.mean(arr) * 100.0), 2) if len(arr) else 0.0,
            "nav": nav,
            "mdd_pct": mdd,
            "csi300_ex_pp": round((nav - c3_nav) * 100.0, 2),
            "l4_n": int(sc.get("s_20cm_l4_v11", 0)),
            "l2_n": int(sc.get("s_20cm_l2_inst", 0)),
            "l1_n": int(sc.get("s_20cm_l1_lowopen", 0)),
            "strats": sc,
        }
    return out


def prepare_s42_ctx(
    assets: dict[str, Any], b41: dict[str, Any], p7c: dict[str, Any],
    exits_cache: dict[tuple[str, str, str], dict[str, Any]],
) -> dict[str, Any]:
    cal_5y_full = [d for d in assets["ra_full"]["cal_5y"] if d <= "2026-11-11"] + [
        d for d in assets["P"]["tf_data_full"]["cal_w"] if d >= "2026-11-12"
    ]
    assets_5y = {**assets, "cal_full": cal_5y_full}
    base_p = {
        "s_5ban": 0.1, "s_duli_20cm": 0.2,
        "s_3to4": 1.0, "s_high": 2.0, "s_2to3": 4.0, "s_1to2": 5.0,
        "s_4to5": 11.0, "s_fangong": 12.0,
        "s_20cm_l4_v11": 13.0, "s_20cm_l2_inst": 13.0, "s_20cm_l1_lowopen": 13.0,
    }
    leg_sids = {"s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"}
    leg30_no20 = b41["df30_9"][~b41["df30_9"]["sid"].isin(leg_sids)].copy()
    leg80_no20 = b41["df80_9"][~b41["df80_9"]["sid"].isin(leg_sids)].copy()

    d5_sz = b41["df_5b"][b41["df_5b"]["actionable_sz_avoid_sw"]]
    d20_l6b = b41["df_d20"][b41["df_d20"]["l6b_switch_on"]]
    t0_5y_30 = s3b._prep_t0_records(d5_sz, "s_5ban", "sig_streak", "2021-11-16", "2026-12-03") + s3b._prep_t0_records(d20_l6b, "s_duli_20cm", "rank_score", "2021-11-16", "2026-12-03")
    t0_5y_80 = (
        s3b._prep_t0_records(d5_sz.assign(net_ret=d5_sz["net_ret_080"], mtm_pairs_json=d5_sz["mtm_pairs_080_json"]), "s_5ban", "sig_streak", "2021-11-16", "2026-12-03")
        + s3b._prep_t0_records(d20_l6b.assign(net_ret=d20_l6b["net_ret_080"], mtm_pairs_json=d20_l6b["mtm_pairs_080_json"]), "s_duli_20cm", "rank_score", "2021-11-16", "2026-12-03")
    )
    # Run S4.2 WITHOUT any 20cm morning legs to map true higher-priority occupancy path across 5Y!
    s30_hi, _ = s3b.run_s41_with_tier0(assets_5y, leg30_no20, leg80_no20, t0_5y_30, t0_5y_80, base_p, "2021-11-16", "2026-12-03")
    d2i_5y = {d: i for i, d in enumerate(cal_5y_full)}
    hi_occ_days: set[str] = set()
    for r in s30_hi["tdf"].itertuples(index=False):
        i0, i1 = d2i_5y.get(str(r.buy_date)[:10]), d2i_5y.get(str(r.exit_date)[:10])
        if i0 is None or i1 is None:
            continue
        hi_occ_days.add(cal_5y_full[i0])
        for k in range(i0 + 1, i1):
            hi_occ_days.add(cal_5y_full[k])
        if int(r.exit_hhmm) > 925:
            hi_occ_days.add(cal_5y_full[i1])
    return {
        "assets": assets, "assets_5y": assets_5y, "cal_5y": cal_5y_full,
        "b41": b41, "p7c": p7c, "exits_cache": exits_cache, "base_p": base_p,
        "leg30_no20": leg30_no20, "leg80_no20": leg80_no20,
        "t0_5y_30": t0_5y_30, "t0_5y_80": t0_5y_80, "hi_occ_days": hi_occ_days,
    }


def run_s42_variant(
    ctx: dict[str, Any], parts: list[tuple[str, str, str, str, pd.DataFrame, np.ndarray, np.ndarray]], thr: float = 70.0,
) -> dict[str, Any]:
    r20_30, r20_80 = build_s42_20cm_records(parts, ctx["exits_cache"], thr=thr)
    d30 = pd.concat([ctx["leg30_no20"], r20_30], ignore_index=True) if not r20_30.empty else ctx["leg30_no20"]
    d80 = pd.concat([ctx["leg80_no20"], r20_80], ignore_index=True) if not r20_80.empty else ctx["leg80_no20"]

    s30_5y, s80_5y = s3b.run_s41_with_tier0(ctx["assets_5y"], d30, d80, ctx["t0_5y_30"], ctx["t0_5y_80"], ctx["base_p"], "2021-11-16", "2026-12-03")
    s30_2y, s80_2y = s3b.run_s41_with_tier0(ctx["assets"], d30, d80, ctx["t0_5y_30"], ctx["t0_5y_80"], ctx["base_p"], "2025-02-14", "2026-12-03")
    sl30_5y = slice_s42_sim(s30_5y, S42_SLICES_5Y)
    sl80_5y = slice_s42_sim(s80_5y, S42_SLICES_5Y)
    sl30_2y = slice_s42_sim(s30_2y, [("LAST_2Y", "2025-02-14", "2026-12-03"), ("DEV_2025", "2025-02-14", "2025-12-31"), ("Y2026", "2026-01-01", "2026-12-03")])
    sl80_2y = slice_s42_sim(s80_2y, [("LAST_2Y", "2025-02-14", "2026-12-03"), ("DEV_2025", "2025-02-14", "2025-12-31"), ("Y2026", "2026-01-01", "2026-12-03")])

    merged_5y = {}
    for ep in sl80_5y:
        merged_5y[ep] = {**sl80_5y[ep], "nav30": sl30_5y[ep]["nav"], "nav80": sl80_5y[ep]["nav"], "mdd30_pct": sl30_5y[ep]["mdd_pct"], "mdd80_pct": sl80_5y[ep]["mdd_pct"]}
    merged_2y = {}
    for ep in sl80_2y:
        merged_2y[ep] = {**sl80_2y[ep], "nav30": sl30_2y[ep]["nav"], "nav80": sl80_2y[ep]["nav"], "mdd30_pct": sl30_2y[ep]["mdd_pct"], "mdd80_pct": sl80_2y[ep]["mdd_pct"]}
    return {"s42_5y": merged_5y, "s42_2y": merged_2y, "_tdf80_5y": s80_5y["tdf"], "_tdf80_2y": s80_2y["tdf"]}


def board_split_diag(df: pd.DataFrame, sc_arr: np.ndarray, km_arr: np.ndarray, p7c: dict[str, Any], leg: str, thr: float = 70.0) -> dict[str, Any]:
    """Diagnostics comparing 688 vs 300 on both >=thr candidate pool and 1-slot picked trades across 5Y."""
    m = km_arr & (sc_arr >= thr) & df["ret_use"].notna()
    pool = df.loc[m].copy()
    pool["r30"] = pool["ret_use"].astype(float)
    pool["r80"] = (1.0 + pool["r30"]) / 0.997 * 0.992 - 1.0
    pool["brd"] = np.where(pool["c6"].astype(str).str.startswith(("688", "689")), "688", "300")
    cands = build_1leg_cands(df, sc_arr, km_arr, leg, thr=thr)
    ev = eval_cands_epochs(cands, p7c, EPOCHS_5Y, keep_picked=True)
    pk_full = ev["FULL_5Y"]["_picked80"].copy()
    pk_full["brd"] = np.where(pk_full["c6"].astype(str).str.startswith(("688", "689")), "688", "300")

    def _split_tbl(src: pd.DataFrame, dt_c: str, r_c: str) -> dict[str, Any]:
        res = {}
        for ep, lo, hi in [("Y21_24", "2021-01-04", "2024-12-31"), ("Y2025", "2025-01-01", "2025-12-31"), ("Y2026", "2026-01-01", "2026-12-03"), ("LAST_2Y", "2025-02-14", "2026-12-03"), ("FULL_5Y", "2021-01-04", "2026-12-03")]:
            sub = src[(src[dt_c] >= lo) & (src[dt_c] <= hi)]
            res[ep] = {}
            for b in ("688", "300"):
                arr = sub.loc[sub["brd"] == b, r_c].to_numpy(float)
                res[ep][b] = {
                    "n": int(len(arr)),
                    "wr80_pct": round(float(np.mean(arr > 0) * 100.0), 1) if len(arr) else 0.0,
                    "avg80_pct": round(float(np.mean(arr) * 100.0), 2) if len(arr) else 0.0,
                    "nav80": round(float(np.prod(1.0 + arr)), 4) if len(arr) else 1.0,
                }
        return res

    return {"pool_ge70_split": _split_tbl(pool, "dt", "r80"), "slot1_picked_split": _split_tbl(pk_full, "dt", "net_ret")}


def trade_diff_and_s42_occ(base_pk80: pd.DataFrame, var_pk80: pd.DataFrame, hi_occ_days: set[str]) -> dict[str, Any]:
    b_map = {r.dt: r for r in (base_pk80.itertuples(index=False) if not base_pk80.empty else [])}
    v_map = {r.dt: r for r in (var_pk80.itertuples(index=False) if not var_pk80.empty else [])}
    swapped, dropped, added = [], [], []
    for d in sorted(set(b_map) | set(v_map)):
        rb, rv = b_map.get(d), v_map.get(d)
        if rb is not None and rv is not None and rb.c6 == rv.c6:
            continue
        is_free = d not in hi_occ_days
        if rb is not None and rv is not None:
            swapped.append({"dt": d, "free_s42": is_free, "old_c6": rb.c6, "old_r80": round(float(rb.net_ret) * 100, 2),
                            "new_c6": rv.c6, "new_r80": round(float(rv.net_ret) * 100, 2), "delta_pp": round((rv.net_ret - rb.net_ret) * 100, 2)})
        elif rb is not None:
            dropped.append({"dt": d, "free_s42": is_free, "c6": rb.c6, "r80": round(float(rb.net_ret) * 100, 2)})
        else:
            added.append({"dt": d, "free_s42": is_free, "c6": rv.c6, "r80": round(float(rv.net_ret) * 100, 2)})
    free_swp = [x for x in swapped if x["free_s42"]]
    free_drp = [x for x in dropped if x["free_s42"]]
    free_add = [x for x in added if x["free_s42"]]
    return {
        "n_same": len(set(b_map) & set(v_map)),
        "n_swapped": len(swapped), "n_dropped": len(dropped), "n_added": len(added),
        "n_swapped_free_s42": len(free_swp), "n_dropped_free_s42": len(free_drp), "n_added_free_s42": len(free_add),
        "swp_avg_delta_pp": round(float(np.mean([x["delta_pp"] for x in swapped])), 2) if swapped else 0.0,
        "free_swp_avg_delta_pp": round(float(np.mean([x["delta_pp"] for x in free_swp])), 2) if free_swp else 0.0,
        "drp_avg80_pct": round(float(np.mean([x["r80"] for x in dropped])), 2) if dropped else 0.0,
        "free_drp_avg80_pct": round(float(np.mean([x["r80"] for x in free_drp])), 2) if free_drp else 0.0,
        "add_avg80_pct": round(float(np.mean([x["r80"] for x in added])), 2) if added else 0.0,
        "free_add_avg80_pct": round(float(np.mean([x["r80"] for x in free_add])), 2) if free_add else 0.0,
        "free_examples": {"swapped": free_swp[:8], "dropped": free_drp[:8], "added": free_add[:8]},
    }
