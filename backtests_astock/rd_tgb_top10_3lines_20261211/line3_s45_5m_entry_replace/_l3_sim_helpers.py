#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_l3_sim_helpers.py — Entry rescaling, fangong basket recompute, untrig exit sim & D15 metrics."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

from _l3_common import FEE_80, SCALE_80_TO_120, W2A5M_DIR  # noqa: E402
from _l3_entry_rules import eval_all_rules_for_bar  # noqa: E402

if str(W2A5M_DIR) not in sys.path:
    sys.path.insert(0, str(W2A5M_DIR))
import _w2a5m_common as wc  # noqa: E402


def rescale_single_trade(
    orig_entry_px: float,
    new_entry_px: float,
    orig_net_ret_080: float,
    orig_mtm_pairs: list[list[Any]],
) -> tuple[float, float, list[list[Any]]]:
    """Hold exit date & exit price strictly fixed; scale only entry price."""
    ratio = float(orig_entry_px) / float(new_entry_px)
    r080 = (1.0 + float(orig_net_ret_080)) * ratio - 1.0
    r120 = (1.0 + r080) * SCALE_80_TO_120 - 1.0
    new_pairs = [[p[0], float(p[1]) * ratio if i == 0 else float(p[1])] for i, p in enumerate(orig_mtm_pairs)]
    return float(r080), float(r120), new_pairs


def sim_fangong_basket_rule(
    row: Any,
    rule: str,
    bars: dict[tuple[str, str], np.ndarray],
    sfc: dict[str, Any],
    cal_all: list[str],
) -> dict[str, Any]:
    """Recompute 3-leg equal-weight fangong basket under 5m entry replacement (missed leg = 1/3 cash)."""
    bd = str(row.buy_date)[:10]
    legs = json.loads(row.legs_json) if isinstance(row.legs_json, str) else row.legs_json
    dmap = sfc["daily_map"]
    stk = sfc["stk"]
    k = len(legs)
    if k == 0:
        return {"status": "MISSED_OTHER"}

    orig_mean = float(np.mean([float(lg["net_ret"]) for lg in legs]))
    fee_adj = (1.0 + float(row.net_ret)) / max(1e-9, 1.0 + orig_mean)

    leg_curves: list[tuple[str, dict[str, float], float]] = []
    statuses: list[str] = []
    fill_hhmms: list[int] = []
    max_ed = bd

    for lg in legs:
        c6 = str(lg["code6"]).zfill(6)
        arr = bars.get((c6, bd))
        dm = dmap.get((c6, bd))
        if arr is None or dm is None:
            statuses.append("NO_5M")
            continue
        if rule == "R0_BASE":
            res_r = {"status": "FILL", "buy_hhmm": 925, "buy_px": float(dm[0])}
        else:
            res_r = eval_all_rules_for_bar(arr, float(dm[4]), float(dm[0]), True).get(rule, {"status": "MISSED_OTHER"})
        statuses.append(res_r["status"])
        if res_r["status"] != "FILL":
            leg_curves.append((bd, {bd: 1.0 / k}, 1.0 / k))
            continue

        fill_hhmms.append(int(res_r["buy_hhmm"]))
        orig_op = float(dm[0])
        new_px = float(res_r["buy_px"])
        ratio = orig_op / new_px
        ed_l = str(lg["exit_date"])[:10]
        max_ed = max(max_ed, ed_l)
        sc_c = stk[c6]
        i0, i1 = sc_c["d2i"][bd], sc_c["d2i"][ed_l]
        buy_adj_new = new_px * float(sc_c["adj_mult"][i0])
        v_end = ((1.0 + float(lg["net_ret"])) * fee_adj * ratio) / k
        curve: dict[str, float] = {}
        for ti in range(i0, i1):
            dt_s = str(sc_c["dates"][ti])
            c_adj = float(sc_c["close"][ti]) * float(sc_c["adj_mult"][ti])
            curve[dt_s] = (c_adj / buy_adj_new) / k
        curve[ed_l] = v_end
        leg_curves.append((ed_l, curve, v_end))

    if not fill_hhmms:
        st_out = "MISSED_ZT" if any(s == "MISSED_ZT" for s in statuses) else "MISSED_NOFILL"
        return {"status": st_out, "buy_hhmm": 0, "buy_px": np.nan}

    dts_span = [d for d in cal_all if bd <= d <= max_ed]
    p_prev = 1.0
    pairs: list[list[Any]] = []
    for dt_s in dts_span:
        p_cur = sum((cv[dt_s] if dt_s <= ed_l else vend) for ed_l, cv, vend in leg_curves)
        pairs.append([dt_s, float(p_cur / p_prev)])
        p_prev = p_cur
    r080 = float(p_prev - 1.0)
    r120 = (1.0 + r080) * SCALE_80_TO_120 - 1.0
    return {
        "status": "FILL", "buy_hhmm": int(min(fill_hhmms)), "buy_px": np.nan,
        "exit_date": max_ed, "exit_hhmm": int(row.exit_hhmm),
        "net_ret_080": r080, "net_ret_120": r120, "mtm_080": pairs,
    }


def sim_untrig_activated_exit(
    stk_c: dict[str, Any], buy_date: str, buy_px: float, exit_mode: str = "X2_ZTRide_ElseT1Cut",
) -> dict[str, Any] | None:
    """Simulate exit for a formerly is_untrig=True candidate now activated by 5m rule."""
    ex_map = wc.sim_paired_exits(stk_c, buy_date, buy_px)
    if ex_map is None or exit_mode not in ex_map:
        return None
    return ex_map[exit_mode]


def calc_leg_split_d15(
    df_fills: pd.DataFrame,
    df_missed_zt: pd.DataFrame,
    df_missed_nofill: pd.DataFrame,
    n_pool_total_by_split: dict[str, int],
    cal_all: list[str],
    hs300_map: dict[str, float],
    splits: list[tuple[str, str, str]],
) -> dict[str, dict[str, Any]]:
    """Compute D15 + missed-winner anatomy across all temporal splits."""
    out: dict[str, dict[str, Any]] = {}
    for lbl, lo, hi in splits:
        n_pool = n_pool_total_by_split[lbl]
        sub_f = df_fills[(df_fills["buy_date"] >= lo) & (df_fills["buy_date"] <= hi)].copy() if not df_fills.empty else pd.DataFrame()
        sub_zt = df_missed_zt[(df_missed_zt["buy_date"] >= lo) & (df_missed_zt["buy_date"] <= hi)] if not df_missed_zt.empty else pd.DataFrame()
        sub_nf = df_missed_nofill[(df_missed_nofill["buy_date"] >= lo) & (df_missed_nofill["buy_date"] <= hi)] if not df_missed_nofill.empty else pd.DataFrame()

        n_zt, n_nf = len(sub_zt), len(sub_nf)
        miss_by_dt = sub_zt.groupby("buy_date").size().to_dict() if not sub_zt.empty else {}
        m = wc.calc_d15_split_metrics(sub_f, miss_by_dt, cal_all, hs300_map, lo, hi)
        m["pool_n"] = int(n_pool)
        m["fill_rate%"] = round(m["n"] / max(1, n_pool) * 100.0, 1)
        m["miss_zt_n"] = int(n_zt)
        m["miss_zt_rate%"] = round(n_zt / max(1, n_pool) * 100.0, 1)
        m["miss_nf_n"] = int(n_nf)
        m["miss_nf_rate%"] = round(n_nf / max(1, n_pool) * 100.0, 1)
        m["avg120%"] = round(float(sub_f["net_ret_120"].mean() * 100.0), 2) if m["n"] > 0 else np.nan
        if m["n"] > 0 and "orig_net_ret_080" in sub_f.columns:
            valid_o = sub_f["orig_net_ret_080"].dropna()
            m["paired_fill_delta80%"] = round(float((sub_f.loc[valid_o.index, "net_ret_080"] - valid_o).mean() * 100.0), 2) if len(valid_o) else np.nan
        else:
            m["paired_fill_delta80%"] = np.nan

        for tag_m, df_m in [("miss_zt", sub_zt), ("miss_nf", sub_nf)]:
            if not df_m.empty and "orig_net_ret_080" in df_m.columns:
                ov = df_m["orig_net_ret_080"].dropna().to_numpy(float)
                m[f"{tag_m}_orig_avg80%"] = round(float(ov.mean() * 100.0), 2) if len(ov) else np.nan
                m[f"{tag_m}_orig_wr%"] = round(float((ov > 0).mean() * 100.0), 1) if len(ov) else np.nan
            else:
                m[f"{tag_m}_orig_avg80%"] = np.nan
                m[f"{tag_m}_orig_wr%"] = np.nan
        out[lbl] = m
    return out
