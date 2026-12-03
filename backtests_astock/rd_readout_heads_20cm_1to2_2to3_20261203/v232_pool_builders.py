#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Pool modifiers for V23.2 (U5_Full) and V23.1 merged single-slot counterfactuals."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
ISE_DIR = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"
RD036_P2 = SIM / "backtests_astock2/rd036_highorder_3way_4way_20261126/part2_other5"
RD038_DIR = SIM / "backtests_astock2/rd038_grand_bundle_assembly_20261126"

for _p in (OUT_DIR, ISE_DIR, RD036_P2, RD038_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _common_rd036 as cm  # noqa: E402
import intraday_sell_engine as ise  # noqa: E402
import tier_priority_engine as tpe  # noqa: E402
from is_sim_utils import close_gap_flip_rank  # noqa: E402


def _clone_vp(vp_in: dict[str, Any], fees: tuple[str, ...]) -> dict[str, Any]:
    return {
        "cal_5y": vp_in["cal_5y"],
        "pools_by_fee": {
            fm: {
                "pool6": vp_in["pools_by_fee"][fm]["pool6"].copy(),
                "ut_df": vp_in["pools_by_fee"][fm]["ut_df"].copy(),
                "ep45": vp_in["pools_by_fee"][fm]["ep45"].copy(),
                "fangong": vp_in["pools_by_fee"][fm]["fangong"].copy(),
            }
            for fm in fees
        },
    }


def apply_20cm_mod(
    ra: dict[str, Any],
    vp_in: dict[str, Any],
    d20_rich: pd.DataFrame,
    mode: str,
    use_u5: bool = True,
    fees: tuple[str, ...] = ("030", "050", "080"),
) -> dict[str, Any]:
    """Rebuild 20cm slot inside vp_in for a given readout mode."""
    max_dt = ra["cal_5y"][-1]
    df = d20_rich[d20_rich["buy_date"] <= max_dt].copy()
    if mode == "mild_floor":
        elig = (df["sc_v23"] >= df["thr_v231"]) & (df["delta_thm"] >= -6.0)
        df = df[elig].copy()
        df["_rk"] = df["sc_v23"]
    else:
        df = df[df["elig_v231"]].copy()
        if mode == "cg_5_8":
            df["_rk"] = close_gap_flip_rank(df, "sc_v23", "dual_t4", 5.0, 8.0, True)
        elif mode == "cg_6_10":
            df["_rk"] = close_gap_flip_rank(df, "sc_v23", "dual_t4", 6.0, 10.0, True)
        elif mode == "ext_yz_5bp":
            df = df[df["bs_ext_yz_sh"] < 0.0005].copy()
            df["_rk"] = df["sc_v23"]
        elif mode == "bcn08_p5":
            df["_rk"] = df["sc_v23"] + 5.0 * df["any_bcn08"].astype(float)
        else:
            raise ValueError(mode)

    cal_set = set(ra["cal_5y"])
    r_20 = {"trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}} if use_u5 else {}
    out = _clone_vp(vp_in, fees)
    for fm in fees:
        fee_rt = float(fm) / 10000.0
        p6 = out["pools_by_fee"][fm]["pool6"]
        p6_cols = list(p6.columns)
        recs = []
        for src in df.to_dict("records"):
            res = ise.sim_trade_causal(src, "20cm", ra, r_20, fee_rt=fee_rt, cal_set=cal_set, strict_base_t1=True)
            res["tier"] = "20cm_S(>=82)"
            res["score"] = float(src["_rk"])
            res["is_untrig"] = False
            recs.append(res)
        raw_df = pd.DataFrame(recs)
        srt = raw_df.sort_values(["buy_date", "score", "code6"], ascending=[True, False, True], kind="mergesort")
        taken, fd = [], ""
        for r_d in srt.to_dict("records"):
            if (not fd) or (str(r_d["buy_date"])[:10] > fd):
                taken.append(r_d)
                fd = str(r_d["exit_date"])[:10]
        sl_df = pd.DataFrame(taken)[p6_cols]
        out["pools_by_fee"][fm]["pool6"] = pd.concat([p6[p6["strategy"] != "20cm"], sl_df], ignore_index=True)
    return out


def apply_1to2_mod(
    ra: dict[str, Any],
    vp_in: dict[str, Any],
    d12_rich: pd.DataFrame,
    delta_vec: np.ndarray,
    fees: tuple[str, ...] = ("030", "050", "080"),
) -> dict[str, Any]:
    cal_5y = ra["cal_5y"]
    max_dt = cal_5y[-1]
    m_dt = (d12_rich["buy_date"] <= max_dt).to_numpy(bool)
    df = d12_rich[m_dt].copy().reset_index(drop=True)
    dv = np.asarray(delta_vec, float)[m_dt]
    df["net_ret"] = df["net_ret_030"].astype(float)
    _, sl_base = cm.sim_strategy("1to2", df, df["sc_v20"].to_numpy(float) + dv, wf_only=False)
    sl_base["score"] = [round(float(x), 1) for x in sl_base["_sc_adj"]]
    sl_base["tier"] = [tpe.assign_physical_tier("1to2", sc) for sc in sl_base["score"]]
    trig_dts = set(sl_base["buy_date"].astype(str).str[:10])

    out = _clone_vp(vp_in, fees)
    for fm in fees:
        p6 = out["pools_by_fee"][fm]["pool6"]
        p6_cols = list(p6.columns)
        rows = []
        for r in sl_base.itertuples(index=False):
            segs = getattr(r, f"mtm_5y_{fm}")
            mtm_pairs = [[cal_5y[int(ti)], float(m)] for ti, m in segs if 0 <= int(ti) < len(cal_5y)] if segs else []
            rows.append({
                "buy_date": str(r.buy_date)[:10], "buy_hhmm": int(r.buy_hhmm),
                "exit_date": str(r.exit_date)[:10], "exit_hhmm": int(r.exit_hhmm),
                "code6": str(r.c6).zfill(6), "name": str(r.name), "strategy": "1to2",
                "tier": str(r.tier), "score": float(r.score), "net_ret": float(getattr(r, f"net_ret_{fm}")),
                "is_untrig": False, "mtm_pairs_json": json.dumps(mtm_pairs),
            })
        sl_df = pd.DataFrame(rows)[p6_cols] if rows else p6.iloc[:0].copy()
        out["pools_by_fee"][fm]["pool6"] = pd.concat([p6[p6["strategy"] != "1to2"], sl_df], ignore_index=True)
        ut = out["pools_by_fee"][fm]["ut_df"]
        out["pools_by_fee"][fm]["ut_df"] = ut[(ut["strategy"] != "1to2") | (~ut["buy_date"].isin(trig_dts))].copy()
    return out


def apply_2to3_mod(
    ra: dict[str, Any],
    vp_in: dict[str, Any],
    d23_rich: pd.DataFrame,
    score_delta: np.ndarray,
    use_u5: bool = True,
    fees: tuple[str, ...] = ("030", "050", "080"),
) -> dict[str, Any]:
    max_dt = ra["cal_5y"][-1]
    m_use = (d23_rich["buy_date"] <= max_dt).to_numpy(bool) & d23_rich["elig_v231"].to_numpy(bool)
    df = d23_rich[m_use].copy()
    df["_rk"] = df["sc_m2"].to_numpy(float) + np.asarray(score_delta, float)[m_use]
    cal_set = set(ra["cal_5y"])
    r_23 = {"unseal_cfg": {"vwap_brk": {"t_start": 1030, "k_bars": 4}}, "vwap_brk": {"t_start": 1330, "k_bars": 3, "max_cur_pct": -0.02}} if use_u5 else {}

    out = _clone_vp(vp_in, fees)
    for fm in fees:
        fee_rt = float(fm) / 10000.0
        p6 = out["pools_by_fee"][fm]["pool6"]
        p6_cols = list(p6.columns)
        recs = []
        for src in df.to_dict("records"):
            res = ise.sim_trade_causal(src, "2to3", ra, r_23, fee_rt=fee_rt, cal_set=cal_set, strict_base_t1=True)
            res["tier"] = "2to3_S(>=96)" if float(src["sc_m2"]) >= 96.0 else "2to3_A(90-95)"
            res["score"] = float(src["_rk"])
            res["is_untrig"] = False
            recs.append(res)
        raw_df = pd.DataFrame(recs)
        sl_df = ise.select_standalone_single_slot(raw_df, "2to3")[p6_cols]
        out["pools_by_fee"][fm]["pool6"] = pd.concat([p6[p6["strategy"] != "2to3"], sl_df], ignore_index=True)
    return out


def apply_3to4_filter(
    ra: dict[str, Any],
    vp_in: dict[str, Any],
    d34_rich: pd.DataFrame,
    keep_mask: np.ndarray,
    use_u5: bool = True,
    fees: tuple[str, ...] = ("030", "050", "080"),
) -> dict[str, Any]:
    max_dt = ra["cal_5y"][-1]
    keep_keys = set(zip(d34_rich.loc[keep_mask, "buy_date"].astype(str).str[:10], d34_rich.loc[keep_mask, "c6"].astype(str).str.zfill(6)))
    e34 = ra["elig_pools"]["3to4"].copy()
    e34["c6"] = e34["code"].astype(str).str.zfill(6)
    e34["buy_date"] = e34["buy_date"].astype(str).str[:10]
    e34 = e34[(e34["buy_date"] <= max_dt) & e34.apply(lambda r: (r["buy_date"], r["c6"]) in keep_keys, axis=1)].copy()

    cal_set = set(ra["cal_5y"])
    r_34 = {"strip_imm": {"risk_thr": 1}, "reopen": {"k_reopen": 2, "t_start": 1000, "vwap_req": True}, "guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.065, "floor_risk": 0.080}, "override_base_guard": True} if use_u5 else {}
    out = _clone_vp(vp_in, fees)
    for fm in fees:
        fee_rt = float(fm) / 10000.0
        p6 = out["pools_by_fee"][fm]["pool6"]
        p6_cols = list(p6.columns)
        recs = []
        for src in e34.to_dict("records"):
            res = ise.sim_trade_causal(src, "3to4", ra, r_34, fee_rt=fee_rt, cal_set=cal_set, strict_base_t1=True)
            sc_v = float(src.get("score_v231", 90.0))
            res["tier"] = "3to4_S(>=102)" if sc_v >= 102.0 else "3to4_A(90-101)"
            res["score"] = sc_v
            res["is_untrig"] = False
            recs.append(res)
        raw_df = pd.DataFrame(recs)
        sl_df = ise.select_standalone_single_slot(raw_df, "3to4")[p6_cols] if not raw_df.empty else p6.iloc[:0].copy()
        out["pools_by_fee"][fm]["pool6"] = pd.concat([p6[p6["strategy"] != "3to4"], sl_df], ignore_index=True)
    return out
