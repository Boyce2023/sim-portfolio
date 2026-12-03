#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Track C Core Experiments: S1 (Market Burst), S2 (KPL Plate Burst), Leader vs Laggard, Community & Friction."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from _tc_eval_engine import evaluate_subset, simulate_tclose_exits


def build_s1_s2_datasets(data: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Build strictly causal event tables for:
      - S1: Market-wide burst (prev 3d max_ret >= +4% or zt >= 130; also +3%/100 mod) -> T first market pullback
      - S2: KPL plate-level burst (T-1 or T-2 plate >= 8 stocks, first divergence today T)
    """
    dates = data["dates"]
    T, N = data["T"], data["N"]
    codes = data["codes"]
    d2i = data["d2i"]
    has_trade = data["has_trade"]
    is_st = data["is_st"]
    days_listed = data["days_listed"]
    close_raw = data["close_raw"]
    amt = data["amt"]
    ret1 = data["ret1"]
    is_zt = data["is_zt"]
    is_dt = data["is_dt"]
    is_locked_dt = data["is_locked_dt"]
    board = data["board"]
    kpl_clean = data["kpl_clean"]
    plate_pit_map = data["plate_pit_map"]

    mkt_ret = data["mkt_ret_ew"]
    mkt_up = data["mkt_up_ratio"]
    mkt_zt = data["mkt_zt_tot"]

    # Base buyable eligibility at T 14:55 (excl ST, BJ, new<20d, px<2, amt<50m, zt/dt)
    base_elig = (
        has_trade & (~is_st) & (days_listed >= 20)
        & (close_raw >= 2.0) & (amt >= 5e7)
        & (~is_zt) & (~is_dt) & (~is_locked_dt)
        & np.isfinite(ret1)
    )
    pull_9to1 = base_elig & (ret1 >= -0.090) & (ret1 <= -0.010)

    # Community 2d-to-T14:55 rolling for jyg/tgb (2026-11-15+)
    jyg_prev1 = np.vstack([np.zeros((1, N), dtype=np.int32), data["jyg_full"][:-1]])
    jyg_2d_pit = data["jyg_pre14"] + jyg_prev1
    tgb_prev1 = np.vstack([np.zeros((1, N), dtype=np.int32), data["tgb_full"][:-1]])
    tgb_2d_pit = data["tgb_pre14"] + tgb_prev1

    i_start = max(5, d2i.get("2021-01-04", 5))
    i_end = d2i.get("2026-12-01", T - 2)

    # --- Precompute S1 dates ---
    burst_strict = (mkt_ret >= 0.04) | (mkt_zt >= 130)
    burst_mod = (mkt_ret >= 0.03) | (mkt_zt >= 100)
    s1_strict_days = []
    s1_mod_days = []
    for ti in range(i_start, i_end + 1):
        if mkt_ret[ti] < 0.0 and mkt_ret[ti - 1] >= 0.0 and mkt_up[ti] < 0.45:
            if any(burst_strict[max(0, ti - 3) : ti]):
                s1_strict_days.append(ti)
            if any(burst_mod[max(0, ti - 3) : ti]):
                s1_mod_days.append(ti)

    def _collect_kpl_theme_map(ti_burst_list: list[int], ti_now: int) -> tuple[dict[int, tuple[int, str, bool, bool, bool]], dict[int, tuple[int, str]]]:
        """
        From burst days (strictly <= ti_now - 1), map j -> (best_rk, plate_name, in_kpl_list, burst_zt, burst_amt_top3)
        and pure laggards from historical PIT membership (first_seen <= dates[ti_now - 1]).
        """
        dt_prev = str(dates[ti_now - 1])
        front_map: dict[int, tuple[int, str, bool, bool, bool]] = {}
        plate_best_rk: dict[str, int] = {}
        for tb in ti_burst_list:
            ds_b = str(dates[tb])
            for pl in kpl_clean.get(ds_b, []):
                pn, rk, j_list = pl["plate"], pl["rank"], pl["j_list"]
                if not j_list:
                    continue
                if pn not in plate_best_rk or rk < plate_best_rk[pn]:
                    plate_best_rk[pn] = rk
                # Identify top 3 amt stocks among this plate's burst list
                j_arr_pl = np.array(j_list, dtype=np.int32)
                amts_pl = amt[tb, j_arr_pl]
                top3_set = set(j_arr_pl[np.argsort(-amts_pl)[:3]].tolist())
                for j in j_list:
                    is_b_zt = bool(is_zt[tb, j])
                    is_top3 = j in top3_set
                    cur = front_map.get(j)
                    if cur is None or (rk < cur[0]) or (rk == cur[0] and (is_b_zt or is_top3)):
                        prev_zt = cur[3] if cur else False
                        prev_t3 = cur[4] if cur else False
                        front_map[j] = (min(rk, cur[0]) if cur else rk, pn if (cur is None or rk < cur[0]) else cur[1], True, is_b_zt or prev_zt, is_top3 or prev_t3)

        laggard_map: dict[int, tuple[int, str]] = {}
        for pn, rk in sorted(plate_best_rk.items(), key=lambda x: x[1]):
            if rk > 8:
                continue
            pit_js = plate_pit_map.get(pn, {})
            for j, fs in pit_js.items():
                if fs <= dt_prev and j not in front_map:
                    if j not in laggard_map or rk < laggard_map[j][0]:
                        laggard_map[j] = (rk, pn)
        return front_map, laggard_map

    # --- Build S1 rows (using s1_mod_days, tagged with is_strict) ---
    s1_set_strict = set(s1_strict_days)
    s1_rows = []
    for ti in s1_mod_days:
        ds = str(dates[ti])
        # Use burst days in [ti-3, ti-1] that actually had burst_mod, plus ti-1
        b_list = [k for k in range(max(0, ti - 3), ti) if burst_mod[k]]
        if (ti - 1) not in b_list:
            b_list.append(ti - 1)
        front_map, laggard_map = _collect_kpl_theme_map(b_list, ti)
        cand_js = np.where(pull_9to1[ti])[0]
        for j in cand_js:
            j = int(j)
            if j in front_map:
                rk, pn, _, b_zt, b_top3 = front_map[j]
                role = "FRONT_ZT" if b_zt else ("FRONT_AMT3" if b_top3 else "FRONT_KPL")
            elif j in laggard_map:
                rk, pn = laggard_map[j]
                role, b_zt, b_top3 = "PURE_LAGGARD", False, False
            else:
                rk, pn, role, b_zt, b_top3 = 99, "NOISE", "NOISE", False, False
            s1_rows.append(_pack_row(ti, ds, j, rk, pn, role, b_zt, b_top3, ti in s1_set_strict, data, jyg_2d_pit, tgb_2d_pit))

    # --- Build S2 rows (KPL plate-level burst >= 8 stocks -> T first divergence) ---
    s2_rows = []
    s2_days_meta = []
    for ti in range(i_start, i_end + 1):
        ds = str(dates[ti])
        # Check plates bursting at T-1 (with n_stocks >= 8), or T-2 (with n_stocks >= 8 and T-1 not diverged)
        div_plates: dict[str, tuple[int, int, int, float]] = {}  # pn -> (rk, n_stk, tb, div_ret)
        for lag, tb in ((1, ti - 1), (2, ti - 2)):
            ds_b = str(dates[tb])
            for pl in kpl_clean.get(ds_b, []):
                pn, rk, n_stk, j_list = pl["plate"], pl["rank"], pl["n_stocks"], pl["j_list"]
                if n_stk < 8 or len(j_list) < 5:
                    continue
                j_arr_pl = np.array(j_list, dtype=np.int32)
                # Check if T is FIRST divergence for this burst
                r_today = ret1[ti, j_arr_pl]
                valid_t = np.isfinite(r_today) & has_trade[ti, j_arr_pl]
                if valid_t.sum() < 4:
                    continue
                mean_t = float(np.mean(r_today[valid_t]))
                up_t = float(np.mean(r_today[valid_t] > 0))
                if not (mean_t < -0.002 and up_t < 0.48):
                    continue
                if lag == 2:
                    r_mid = ret1[ti - 1, j_arr_pl]
                    vm = np.isfinite(r_mid) & has_trade[ti - 1, j_arr_pl]
                    if vm.sum() < 4 or float(np.mean(r_mid[vm])) < 0.0:
                        continue  # Already diverged at T-1
                if pn not in div_plates or rk < div_plates[pn][0]:
                    div_plates[pn] = (rk, n_stk, tb, mean_t)

        if not div_plates:
            continue
        s2_days_meta.append((ds, len(div_plates), sum(1 for v in div_plates.values() if v[1] >= 10)))

        # Assign each stock on day ti to best diverging plate
        front_s2: dict[int, tuple[int, int, str, int, bool, bool]] = {}
        for pn, (rk, n_stk, tb, _) in sorted(div_plates.items(), key=lambda x: x[1][0]):
            # Match stocks in that plate on day tb
            pl_obj = next((p for p in kpl_clean.get(str(dates[tb]), []) if p["plate"] == pn), None)
            if not pl_obj:
                continue
            j_arr_pl = np.array(pl_obj["j_list"], dtype=np.int32)
            amts_pl = amt[tb, j_arr_pl]
            top3_set = set(j_arr_pl[np.argsort(-amts_pl)[:3]].tolist())
            for j in pl_obj["j_list"]:
                is_b_zt = bool(is_zt[tb, j])
                is_top3 = j in top3_set
                cur = front_s2.get(j)
                if cur is None or rk < cur[0]:
                    front_s2[j] = (rk, n_stk, pn, tb, is_b_zt, is_top3)

        laggard_s2: dict[int, tuple[int, int, str]] = {}
        dt_prev = str(dates[ti - 1])
        for pn, (rk, n_stk, tb, _) in sorted(div_plates.items(), key=lambda x: x[1][0]):
            if rk > 3:
                continue
            for j, fs in plate_pit_map.get(pn, {}).items():
                if fs <= dt_prev and j not in front_s2:
                    if j not in laggard_s2 or rk < laggard_s2[j][0]:
                        laggard_s2[j] = (rk, n_stk, pn)

        cand_js = np.where(pull_9to1[ti])[0]
        for j in cand_js:
            j = int(j)
            if j in front_s2:
                rk, n_stk, pn, tb, b_zt, b_top3 = front_s2[j]
                role = "FRONT_ZT" if b_zt else ("FRONT_AMT3" if b_top3 else "FRONT_KPL")
                is_burst10 = n_stk >= 10
            elif j in laggard_s2:
                rk, n_stk, pn = laggard_s2[j]
                role, b_zt, b_top3 = "PURE_LAGGARD", False, False
                is_burst10 = n_stk >= 10
            else:
                rk, n_stk, pn, role, b_zt, b_top3, is_burst10 = 99, 0, "NOISE", "NOISE", False, False, False
            row = _pack_row(ti, ds, j, rk, pn, role, b_zt, b_top3, is_burst10, data, jyg_2d_pit, tgb_2d_pit)
            row["plate_n_stk"] = n_stk
            s2_rows.append(row)

    df_s1 = pd.DataFrame(s1_rows)
    df_s2 = pd.DataFrame(s2_rows)
    meta = {
        "s1_strict_days": len(s1_strict_days),
        "s1_mod_days": len(s1_mod_days),
        "s2_days_8": len(s2_days_meta),
        "s2_days_10": sum(1 for _, _, c10 in s2_days_meta if c10 > 0),
        "s1_strict_dates_sample": [str(dates[i]) for i in s1_strict_days[-10:]],
    }
    return df_s1, df_s2, meta


def _pack_row(
    ti: int,
    ds: str,
    j: int,
    rk: int,
    pn: str,
    role: str,
    b_zt: bool,
    b_top3: bool,
    strict_flag: bool,
    data: dict[str, Any],
    jyg_2d_pit: np.ndarray,
    tgb_2d_pit: np.ndarray,
) -> dict[str, Any]:
    xq_base = max(float(data["xq_ma20_prev"][ti, j]) * 2.0, 0.5)
    gb_base = max(float(data["gb_ma20_prev"][ti, j]), 1.0)
    return {
        "ti": ti,
        "date": ds,
        "j": j,
        "code": str(data["codes"][j]),
        "board": int(data["board"][j]),
        "kpl_rk": int(rk),
        "plate": pn,
        "role": role,
        "burst_zt": bool(b_zt),
        "burst_amt3": bool(b_top3),
        "is_strict_flag": bool(strict_flag),
        "ret_t": float(data["ret1"][ti, j]),
        "amt_yi": float(data["amt"][ti, j]) / 1e8,
        "float_mv_yi": float(data["float_mv"][ti, j]),
        "r5": float(data["r5"][ti, j]) if np.isfinite(data["r5"][ti, j]) else 0.0,
        "r20": float(data["r20"][ti, j]) if np.isfinite(data["r20"][ti, j]) else 0.0,
        "mkt_ret_t": float(data["mkt_ret_ew"][ti]),
        "mkt_up_t": float(data["mkt_up_ratio"][ti]),
        "xq_pre1455": int(data["xq_pre1455"][ti, j]),
        "xq_intraday": int(data["xq_intraday"][ti, j]),
        "xq_2d": int(data["xq_2d_pit"][ti, j]),
        "xq_spike": float(data["xq_2d_pit"][ti, j]) / xq_base,
        "gb_pre1455": int(data["gb_pre1455"][ti, j]),
        "gb_intraday": int(data["gb_intraday"][ti, j]),
        "gb_2d": int(data["gb_2d_pit"][ti, j]),
        "gb_spike": float(data["gb_pre1455"][ti, j]) / gb_base,
        "jyg_2d": int(jyg_2d_pit[ti, j]),
        "tgb_2d": int(tgb_2d_pit[ti, j]),
        "plate_n_stk": 0,
    }


def attach_exits(df: pd.DataFrame, data: dict[str, Any]) -> pd.DataFrame:
    if len(df) == 0:
        return df
    t_arr = df["ti"].to_numpy(dtype=np.int32)
    j_arr = df["j"].to_numpy(dtype=np.int32)
    sims = simulate_tclose_exits(t_arr, j_arr, data, modes=["H1_CLOSE", "H1_OPEN", "H2_CLOSE", "H3_CLOSE"])
    out = df.copy()
    for m, (gr, ex, dd) in sims.items():
        out[f"gr_{m}"] = gr
        out[f"ex_{m}"] = ex
        out[f"dd_{m}"] = dd
    return out


def run_prop_table(
    df: pd.DataFrame,
    slices: list[tuple[str, pd.Series, pd.Series]],
    data: dict[str, Any],
    exit_mode: str = "H1_CLOSE",
    costs: tuple[float, ...] = (0.0030,),
) -> dict[str, Any]:
    """Evaluate a list of (label, mask_series, rank_score_series) across friction levels."""
    dates_all = data["dates"]
    csi300_c = data["csi300_c"]
    out: dict[str, Any] = {}
    for label, mask, rank_s in slices:
        sub = df[mask]
        if len(sub) == 0:
            out[label] = {"n_raw": 0}
            continue
        b_dt = sub["date"].to_numpy(dtype=str)
        b_ti = sub["ti"].to_numpy(dtype=np.int32)
        e_ti = sub[f"ex_{exit_mode}"].to_numpy(dtype=np.int32)
        gr = sub[f"gr_{exit_mode}"].to_numpy(dtype=np.float64)
        rsc = rank_s.loc[sub.index].to_numpy(dtype=np.float64)
        by_cost = {}
        for c in costs:
            bps = int(round(c * 10000))
            by_cost[f"{bps}bps"] = evaluate_subset(b_dt, b_ti, e_ti, gr, rsc, dates_all, csi300_c, cost_rt=c)
        out[label] = by_cost if len(costs) > 1 else by_cost[f"{int(round(costs[0]*10000))}bps"]
    return out


def run_all_market_community_control(data: dict[str, Any]) -> dict[str, Any]:
    """
    Proposition 2 full-market baseline: Across ALL 2021-2026-11-12 pullback stocks (-9%..-1% on market down days),
    compare Xueqiu & Guba strictly PIT <= T 14:55:00 signal vs non-mentioned.
    """
    dates = data["dates"]
    d2i = data["d2i"]
    i0 = max(25, d2i.get("2021-01-04", 25))
    i1 = min(d2i.get("2026-11-12", data["T"] - 2), data["T"] - 2)

    has_trade = data["has_trade"]
    is_st = data["is_st"]
    days_listed = data["days_listed"]
    close_raw = data["close_raw"]
    amt = data["amt"]
    ret1 = data["ret1"]
    is_zt = data["is_zt"]
    is_dt = data["is_dt"]
    is_locked_dt = data["is_locked_dt"]
    mkt_ret = data["mkt_ret_ew"]

    base = (
        has_trade & (~is_st) & (days_listed >= 20)
        & (close_raw >= 2.0) & (amt >= 5e7)
        & (~is_zt) & (~is_dt) & (~is_locked_dt)
        & (ret1 >= -0.090) & (ret1 <= -0.010)
    )
    # Market divergence / down days (mkt_ret < 0)
    t_list, j_list = [], []
    for ti in range(i0, i1 + 1):
        if mkt_ret[ti] < 0.0:
            js = np.where(base[ti])[0]
            if len(js):
                t_list.append(np.full(len(js), ti, dtype=np.int32))
                j_list.append(js.astype(np.int32))
    t_arr = np.concatenate(t_list)
    j_arr = np.concatenate(j_list)
    sims = simulate_tclose_exits(t_arr, j_arr, data, modes=["H1_CLOSE"])
    gr, ex, _ = sims["H1_CLOSE"]

    xq_2d = data["xq_2d_pit"][t_arr, j_arr]
    xq_in = data["xq_intraday"][t_arr, j_arr]
    xq_sp = xq_2d / np.maximum(data["xq_ma20_prev"][t_arr, j_arr] * 2.0, 0.5)
    gb_pre = data["gb_pre1455"][t_arr, j_arr]
    gb_sp = gb_pre / np.maximum(data["gb_ma20_prev"][t_arr, j_arr], 1.0)
    b_dt = dates[t_arr]
    amt_sc = amt[t_arr, j_arr]

    groups = {
        "MktDown_All_Pullback": np.ones(len(t_arr), dtype=bool),
        "MktDown_XQ_2D_0": xq_2d == 0,
        "MktDown_XQ_2D_ge1": xq_2d >= 1,
        "MktDown_XQ_2D_ge3": xq_2d >= 3,
        "MktDown_XQ_Intraday_ge1": xq_in >= 1,
        "MktDown_XQ_Spike_ge3x": (xq_2d >= 2) & (xq_sp >= 3.0),
        "MktDown_Guba_Cold_lt0.8x": gb_sp < 0.8,
        "MktDown_Guba_Mid_0.8_2x": (gb_sp >= 0.8) & (gb_sp < 2.0),
        "MktDown_Guba_Hot_ge2x": gb_sp >= 2.0,
        "MktDown_Guba_Extreme_ge4x": gb_sp >= 4.0,
    }
    res = {}
    for k, m in groups.items():
        res[k] = evaluate_subset(b_dt[m], t_arr[m], ex[m], gr[m], amt_sc[m], dates, data["csi300_c"], cost_rt=0.0030)

    # Yearly breakdown & Guba-active-universe control (avoid 2025-2026 crawl-drop Simpson bias)
    gb_ma = data["gb_ma20_prev"][t_arr, j_arr]
    yr_arr = np.array([str(d)[:4] for d in b_dt])
    yearly = {}
    for y in ("2021", "2022", "2023", "2024", "2025", "2026"):
        my = yr_arr == y
        def _stat(m_sub: np.ndarray) -> dict[str, Any]:
            v = m_sub & np.isfinite(gr)
            n_v = int(v.sum())
            return {
                "n": n_v,
                "gross_mean_pct": round(float(np.mean(gr[v])) * 100, 3) if n_v else None,
                "net30_mean_pct": round((float(np.mean(gr[v])) - 0.003) * 100, 3) if n_v else None,
                "wr_net30_pct": round(float(np.mean((gr[v] - 0.003) > 0)) * 100, 1) if n_v else None,
            }
        yearly[y] = {
            "all": _stat(my),
            "xq_0": _stat(my & (xq_2d == 0)),
            "xq_ge1": _stat(my & (xq_2d >= 1)),
            "xq_ge3": _stat(my & (xq_2d >= 3)),
            "gb_active": _stat(my & (gb_ma >= 0.5)),
            "gb_cold_act": _stat(my & (gb_ma >= 0.5) & (gb_sp < 0.8)),
            "gb_hot2x_act": _stat(my & (gb_ma >= 0.5) & (gb_sp >= 2.0)),
        }
    res["yearly_audit"] = yearly
    return res
