#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_s42_table2_lib.py — Strict PIT T-1 Table 2 & ZSXQ SW2 loader, S4.2 baseline, variants & refill/empty-day audit."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
S41_DIR = SIM / "backtests_astock/rd_s41_astock2_absorption_audit_20261204"
AUDIT_CAP_DIR = SIM / "backtests_astock/rd_20cm_l2_l4_independent_cap_audit_20261204"
U31_DIR = SIM / "backtests_astock/rd_20cm_unified_3in1_amp_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
COL_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"

for _p in (str(OUT_DIR), str(S41_DIR), str(AUDIT_CAP_DIR), str(U31_DIR), str(YF_DIR), str(COL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _audit_lib as alib  # noqa: E402
import _audit_m_features as amf  # noqa: E402
import _u31_data_lib as pdl  # noqa: E402
import _u31_scorers as sc  # noqa: E402
import _u31_sim_lib as sl  # noqa: E402
import step1_run_20cm_legs_audit as s1  # noqa: E402

LEGS = ("L4_V11_DeepOpen", "L2_Inst", "L1_LowOpen")
LEG_TO_SID = {
    "L4_V11_DeepOpen": "s_20cm_l4_v11",
    "L2_Inst": "s_20cm_l2_inst",
    "L1_LowOpen": "s_20cm_l1_lowopen",
}

VARIANTS = [
    "BASE",
    "A1_Hard50",
    "A2_Hard40",
    "A3_SoftPen6",
    "A3_SoftPen10",
    "A3_SoftPen15",
    "A4_LinearTilt6",
    "A4_LinearTilt10",
    "B1_SiphonPen_q67_4",
    "B1_SiphonPen_q67_8",
    "B1_SiphonPen_q80_4",
    "B1_SiphonPen_q80_8",
    "B2_InvertU_3367_4",
    "B2_InvertU_3367_8",
    "B2_InvertU_2080_4",
    "B2_InvertU_2080_8",
]


def assert_no_fwd_cols(cols: list[str], tag: str) -> None:
    bad = [c for c in cols if c.startswith("fwd_")]
    assert not bad, f"PIT VIOLATION in {tag}: forbidden fwd_* cols {bad}"


def load_table2_and_zsxq_pit() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str], dict[str, float], dict[str, str], dict[str, Any]]:
    """Load strictly PIT SW2 Table 2, ZSXQ SW2 quadrant, stock->sw2 map, and DEV-frozen quantiles."""
    mr_cols = [
        "trade_date", "theme_layer", "theme_name",
        "score_track4_reflex", "score_track2_money",
        "F_big_core_net", "F_big_core_up5",
    ]
    assert_no_fwd_cols(mr_cols, "mainline_reflexivity_pit")
    mr = pd.read_parquet(SIM / "data/feature_store/mainline_reflexivity_pit.parquet", columns=mr_cols)
    sw2 = mr[mr["theme_layer"] == "SW2"].copy()
    sw2["trade_date"] = sw2["trade_date"].astype(str).str[:10]
    sw2["t4_pct"] = sw2.groupby("trade_date")["score_track4_reflex"].rank(pct=True).astype(np.float64)
    sw2["t2_pct"] = sw2.groupby("trade_date")["score_track2_money"].rank(pct=True).astype(np.float64)

    mkt_day = sw2.groupby("trade_date", as_index=False).agg(
        mkt_big_core_net=("F_big_core_net", "sum"),
        mkt_big_core_up5=("F_big_core_up5", "sum"),
    )
    dev_mkt = mkt_day[(mkt_day["trade_date"] >= pdl.DEV_LO) & (mkt_day["trade_date"] <= pdl.DEV_HI)]
    dev_q = {
        "q20": float(dev_mkt["mkt_big_core_net"].quantile(0.20)),
        "q33": float(dev_mkt["mkt_big_core_net"].quantile(0.33)),
        "q50": float(dev_mkt["mkt_big_core_net"].quantile(0.50)),
        "q67": float(dev_mkt["mkt_big_core_net"].quantile(0.67)),
        "q80": float(dev_mkt["mkt_big_core_net"].quantile(0.80)),
        "up5_q67": float(dev_mkt["mkt_big_core_up5"].quantile(0.67)),
        "up5_q80": float(dev_mkt["mkt_big_core_up5"].quantile(0.80)),
        "dev_days": int(len(dev_mkt)),
    }

    tm = pd.read_parquet(SIM / "data/local_stock_theme_master.parquet", columns=["code6", "sw2"])
    tm["c6"] = tm["code6"].astype(str).str.zfill(6)
    sw2_map = dict(zip(tm["c6"], tm["sw2"].astype(str)))

    zq = pd.read_parquet(
        SIM / "data/feature_store/zsxq_theme_pit_features.parquet",
        columns=["trade_date", "theme_layer", "theme_name", "zsxq_quadrant"],
    )
    zq = zq[zq["theme_layer"] == "SW2"].copy()
    zq["trade_date"] = zq["trade_date"].astype(str).str[:10]

    fc_cal = sorted(
        pd.read_parquet(SIM / "data/feature_store/stock_flow_chip_pit.parquet", columns=["date"])["date"]
        .astype(str).str[:10].unique().tolist()
    )
    prev_map = {fc_cal[i]: fc_cal[i - 1] for i in range(1, len(fc_cal))}

    pit_meta = {
        "sw2_themes_in_table2": int(sw2["theme_name"].nunique()),
        "table2_date_min": str(sw2["trade_date"].min()),
        "table2_date_max": str(sw2["trade_date"].max()),
        "dev_frozen_quantiles": dev_q,
    }
    return sw2, mkt_day, sw2_map, dev_q, prev_map, zq, pit_meta


def build_s42_leg_df(
    d: dict[str, Any],
    ns: dict[str, tuple[float, float]],
    leg: str,
    sw2_df: pd.DataFrame,
    mkt_day: pd.DataFrame,
    sw2_map: dict[str, str],
    prev_map: dict[str, str],
    zq_df: pd.DataFrame,
    l4_s42_cache: pd.DataFrame | None = None,
    p_mult: np.ndarray | None = None,
) -> pd.DataFrame:
    """Build S4.2 baseline pre-threshold dataframe with strictly PIT T-1 Table 2 & ZSXQ features."""
    raw = s1.build_raw_leg_df(d, ns, leg, p_mult=p_mult)
    if leg == "L4_V11_DeepOpen":
        if l4_s42_cache is None:
            f1 = amf.attach_t1_price_and_sw2_features(raw[["dt", "c6"]])
            f2 = amf.attach_t1_w4b1_and_name_theme_features(raw[["dt", "c6"]], f1["sig_dt"])
            raw = pd.concat([raw.reset_index(drop=True), f1.reset_index(drop=True), f2.reset_index(drop=True)], axis=1)
        else:
            raw = raw.merge(
                l4_s42_cache[["dt", "c6", "b1_250", "b2_clean"]].drop_duplicates(["dt", "c6"]),
                on=["dt", "c6"], how="left",
            )
        bl = set(json.loads((SIM / "data/zsxq_keyword_collision_blacklist.json").read_text(encoding="utf-8"))["codes"])
        raw["score_uni"] = raw["score_uni"] - np.minimum(8.0, 4.0 * raw["b1_250"].fillna(0.0).to_numpy(float))
        raw = raw[(~raw["b2_clean"].fillna(False).to_numpy(bool)) & (~raw["c6"].isin(bl).to_numpy(bool))].reset_index(drop=True)

    raw["dt"] = raw["dt"].astype(str).str[:10]
    raw["c6"] = raw["c6"].astype(str).str.zfill(6)
    raw["sig_dt"] = raw["dt"].map(prev_map)
    assert raw["sig_dt"].notna().all(), f"Missing sig_dt on {leg}"
    assert (raw["sig_dt"] < raw["dt"]).all(), f"PIT sig_dt >= dt violation on {leg}"

    raw["sw2"] = raw["c6"].map(sw2_map).fillna("")
    sw2_sub = sw2_df[["trade_date", "theme_name", "score_track4_reflex", "score_track2_money", "t4_pct", "t2_pct"]].rename(
        columns={"trade_date": "_mr_dt"}
    )
    out = raw.merge(sw2_sub, left_on=["sig_dt", "sw2"], right_on=["_mr_dt", "theme_name"], how="left")
    assert out["t4_pct"].notna().all(), f"Missing Table 2 t4_pct on {leg}"
    assert (out["_mr_dt"] == out["sig_dt"]).all() and (out["_mr_dt"] < out["dt"]).all(), "PIT Table 2 date violation!"

    mkt_sub = mkt_day.rename(columns={"trade_date": "_mkt_dt"})
    out = out.merge(mkt_sub, left_on="sig_dt", right_on="_mkt_dt", how="left")
    assert out["mkt_big_core_net"].notna().all(), f"Missing mkt_big_core_net on {leg}"
    assert (out["_mkt_dt"] == out["sig_dt"]).all() and (out["_mkt_dt"] < out["dt"]).all(), "PIT mkt date violation!"

    zq_sub = zq_df[["trade_date", "theme_name", "zsxq_quadrant"]].rename(columns={"trade_date": "_zq_dt"})
    out = out.merge(zq_sub, left_on=["sig_dt", "sw2"], right_on=["_zq_dt", "theme_name"], how="left", suffixes=("", "_zq"))
    out["zsxq_quadrant"] = out["zsxq_quadrant"].fillna("Z_Q0_Neutral")
    return out.reset_index(drop=True)


def _active_hold_days(picked_df: pd.DataFrame, cal_ep: list[str]) -> set[str]:
    if picked_df is None or picked_df.empty:
        return set()
    d2i = {d: i for i, d in enumerate(cal_ep)}
    held: set[str] = set()
    for r in picked_df.itertuples(index=False):
        i0, i1 = d2i.get(str(r.dt)[:10]), d2i.get(str(r.exit_dt)[:10])
        if i0 is not None and i1 is not None:
            for k in range(i0, i1 + 1):
                held.add(cal_ep[k])
    return held


def compute_empty_day_and_refill_diff(
    base_picked: pd.DataFrame,
    var_picked: pd.DataFrame,
    base_cands: pd.DataFrame,
    promoted_df: pd.DataFrame,
    cal_ep: list[str],
    lo_dt: str,
    hi_dt: str,
) -> dict[str, Any]:
    """Full refill & empty-day audit for one epoch."""
    b_hold = _active_hold_days(base_picked, cal_ep)
    v_hold = _active_hold_days(var_picked, cal_ep)
    empty_base = len(cal_ep) - len(b_hold)
    empty_var = len(cal_ep) - len(v_hold)

    b_keys = set(zip(base_picked["dt"], base_picked["c6"])) if not base_picked.empty else set()
    v_keys = set(zip(var_picked["dt"], var_picked["c6"])) if not var_picked.empty else set()
    b_cand_dts = set(base_cands.loc[(base_cands["dt"] >= lo_dt) & (base_cands["dt"] <= hi_dt), "dt"].astype(str))

    dropped_rets = []
    if not base_picked.empty:
        for r in base_picked.itertuples(index=False):
            if (r.dt, r.c6) not in v_keys:
                dropped_rets.append(float(r.net_ret) * 100.0)

    refilled_rets, new_from_flat_rets, new_from_nocand_rets, replace_shift_rets = [], [], [], []
    if not var_picked.empty:
        for r in var_picked.itertuples(index=False):
            if (r.dt, r.c6) not in b_keys:
                nr_pct = float(r.net_ret) * 100.0
                refilled_rets.append(nr_pct)
                if r.dt not in b_hold:
                    new_from_flat_rets.append(nr_pct)
                else:
                    replace_shift_rets.append(nr_pct)
                if r.dt not in b_cand_dts:
                    new_from_nocand_rets.append(nr_pct)

    buy_turned_empty_n = int(sum(1 for d in (set(base_picked["dt"]) if not base_picked.empty else set()) if d not in v_hold))

    p_sub = promoted_df[(promoted_df["dt"] >= lo_dt) & (promoted_df["dt"] <= hi_dt)] if not promoted_df.empty else promoted_df
    p_rets = (p_sub["ret_use"].to_numpy(float) * 100.0) if not p_sub.empty else np.array([], dtype=float)

    def _stats(arr: list[float] | np.ndarray) -> tuple[int, float, float]:
        a = np.asarray(arr, dtype=float)
        if len(a) == 0:
            return 0, 0.0, 0.0
        return int(len(a)), round(float(np.mean(a > 0) * 100.0), 2), round(float(np.mean(a)), 2)

    dn, dwr, dm = _stats(dropped_rets)
    rn, rwr, rm = _stats(refilled_rets)
    fn, fwr, fm = _stats(new_from_flat_rets)
    ncn, ncwr, ncm = _stats(new_from_nocand_rets)
    rsn, rswr, rsm = _stats(replace_shift_rets)
    pn, pwr, pm = _stats(p_rets)

    return {
        "empty_days_base": empty_base, "empty_days_var": empty_var, "empty_days_delta": empty_var - empty_base,
        "buy_day_turned_empty_n": buy_turned_empty_n,
        "dropped_n": dn, "dropped_wr_pct": dwr, "dropped_mean_pct": dm,
        "refilled_n": rn, "refilled_wr_pct": rwr, "refilled_mean_pct": rm,
        "replace_shift_n": rsn, "replace_shift_wr_pct": rswr, "replace_shift_mean_pct": rsm,
        "new_from_flat_n": fn, "new_from_flat_wr_pct": fwr, "new_from_flat_mean_pct": fm,
        "new_from_nocand_n": ncn, "new_from_nocand_wr_pct": ncwr, "new_from_nocand_mean_pct": ncm,
        "promoted_cand_n": pn, "promoted_cand_wr_pct": pwr, "promoted_cand_mean_pct": pm,
    }


def check_pass_both_epochs(base_res: dict[str, Any], var_res: dict[str, Any]) -> bool:
    """Strict GO criterion: beats baseline on BOTH DEV_2025 AND OOS_2026 in NAV(30/80), avg_30/80bps & ex3 (with real change)."""
    d0, o0 = base_res["dev_2025"], base_res["oos_2026"]
    d1, o1 = var_res["dev_2025"], var_res["oos_2026"]
    changed = (d1["nav"] != d0["nav"]) or (o1["nav"] != o0["nav"]) or (d1["n"] != d0["n"]) or (o1["n"] != o0["n"])
    if not changed:
        return False
    dev_ok = (
        (d1["nav"] >= d0["nav"] * 1.001)
        and (d1["nav_80bps"] >= d0["nav_80bps"] * 1.001)
        and (d1["avg_30bps_pct"] >= d0["avg_30bps_pct"] - 0.05)
        and (d1["ex3_pct"] >= d0["ex3_pct"] - 0.05)
    )
    oos_ok = (
        (o1["nav"] >= o0["nav"] * 1.001)
        and (o1["nav_80bps"] >= o0["nav_80bps"] * 1.001)
        and (o1["avg_30bps_pct"] >= o0["avg_30bps_pct"] - 0.05)
        and (o1["ex3_pct"] >= o0["ex3_pct"] - 0.05)
    )
    return bool(dev_ok and oos_ok)



def apply_table2_variant(
    df: pd.DataFrame,
    leg: str,
    var_name: str,
    dev_q: dict[str, float],
    thr_uni: float = 70.0,
    vp: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, int, pd.DataFrame]:
    """Apply Table 2 / Siphon variant independently on ONE leg."""
    p = vp or {}
    s0 = df["score_uni"].to_numpy(float).copy()
    s = s0.copy()
    t4 = df["t4_pct"].to_numpy(float)
    mb = df["mkt_big_core_net"].to_numpy(float)
    mask = np.ones(len(df), dtype=bool)
    trig = 0

    def _run_token(tok: str) -> None:
        nonlocal s, mask, trig
        if tok == "BASE":
            return
        if tok == "A1_Hard50":
            c = p.get("t4_cut50", 0.50)
            m = t4 >= c
            trig += int((~m).sum())
            mask &= m
        elif tok == "A2_Hard40":
            c = p.get("t4_cut40", 0.40)
            m = t4 >= c
            trig += int((~m).sum())
            mask &= m
        elif tok.startswith("A3_SoftPen"):
            pen = p.get("pen_a3", float(tok.replace("A3_SoftPen", "")))
            c = p.get("t4_cut50", 0.50)
            hit = t4 < c
            trig += int(hit.sum())
            s = s - np.where(hit, pen, 0.0)
        elif tok.startswith("A4_LinearTilt"):
            w = p.get("w_tilt", float(tok.replace("A4_LinearTilt", "")))
            c = p.get("t4_cut50", 0.50)
            trig += int(len(df))
            s = s + (t4 - c) * w
        elif tok.startswith("B1_SiphonPen_"):
            _, _, qk, pen_s = tok.split("_")
            pen = p.get("pen_b1", float(pen_s))
            q_thr = dev_q[qk] * p.get("q_mult", 1.0)
            hit = mb > q_thr
            trig += int(hit.sum())
            s = s - np.where(hit, pen, 0.0)
        elif tok.startswith("B2_InvertU_"):
            _, _, band, pen_s = tok.split("_")
            pen = p.get("pen_b2", float(pen_s))
            ql_k, qh_k = ("q33", "q67") if band == "3367" else ("q20", "q80")
            q_lo = dev_q[ql_k] * p.get("q_lo_mult", 1.0)
            q_hi = dev_q[qh_k] * p.get("q_hi_mult", 1.0)
            hit = (mb < q_lo) | (mb > q_hi)
            trig += int(hit.sum())
            s = s - np.where(hit, pen, 0.0)
        else:
            raise ValueError(f"Unknown variant token: {tok}")

    for part in var_name.split("+"):
        _run_token(part)

    keep = (s >= thr_uni) & mask
    f = df[keep].copy()
    f["_sc_var"] = s[keep]
    promoted_mask = (s0 < thr_uni) & keep
    promoted_df = df[promoted_mask].copy()
    if not promoted_df.empty:
        promoted_df["_sc_var"] = s[promoted_mask]

    out = pd.DataFrame({
        "dt": f["dt"], "exit_dt": f["ed_use"], "hhmm": 925, "c6": f["c6"],
        "name": f["name"], "ret_gross": (1.0 + f["ret_use"]) / (1.0 - 0.003) - 1.0,
        "score": f["_sc_var"], "tie_bps": f["tie_bps"],
        "buy_ao": f["adj_open"], "leg": leg,
        "prev_float_mv_yi": f["prev_float_mv_yi"], "prev_zt_cnt_20d": f["prev_zt_cnt_20d"],
        "t4_pct": f["t4_pct"], "mkt_big_core_net": f["mkt_big_core_net"],
    })
    out = out.sort_values(["dt", "c6", "score", "tie_bps"], ascending=[True, True, False, False], kind="mergesort")
    return out.drop_duplicates(["dt", "c6"], keep="first").reset_index(drop=True), trig, promoted_df
