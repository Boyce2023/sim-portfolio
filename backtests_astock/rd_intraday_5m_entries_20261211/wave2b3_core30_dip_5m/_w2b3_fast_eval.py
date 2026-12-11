#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2b3_fast_eval.py — Zero-copy chronological 1/2-slot cash MTM & D15 evaluator."""
from __future__ import annotations

import sys
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import _w2b3_exits_and_eval as we  # noqa: E402

ALL_EPOCHS = [
    ("21_23_IS", "2021-01-01", "2023-12-31"),
    ("24_25_VAL", "2024-01-01", "2025-12-31"),
    ("26_OOS", "2026-01-01", "2026-12-10"),
    ("21_24", "2021-01-01", "2024-12-31"),
    ("25", "2025-01-01", "2025-12-31"),
    ("ALL", "2021-01-01", "2026-12-10"),
]


def _sim_fast_kslot(
    by_dt: dict[str, list[dict[str, Any]]],
    cal_sp: list[str],
    hs_x: float,
    stk: dict[str, dict[str, Any]],
    max_slots: int,
    blk_set: set[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    T = len(cal_sp)
    if T == 0:
        return {"slot_n": 0, "slot_80x": 1.0, "slot_120x": 1.0, "mdd80%": 0.0, "net_ex300_x": round(1.0 - hs_x, 4), "geo_ex300_x": round(1.0 / hs_x if hs_x > 0 else 1.0, 4), "taken": []}
    cash80, cash120 = 1.0, 1.0
    open80: list[dict[str, Any]] = []
    open120: list[dict[str, Any]] = []
    taken: list[dict[str, Any]] = []
    nav80 = np.ones(T, dtype=np.float64)
    nav120 = np.ones(T, dtype=np.float64)

    for idx, dt in enumerate(cal_sp):
        cands_dt = by_dt.get(dt)
        if cands_dt:
            c925 = [c for c in cands_dt if c["buy_hhmm"] <= 925]
            cam1 = [c for c in cands_dt if 925 < c["buy_hhmm"] <= 1030]
            cpm = [c for c in cands_dt if c["buy_hhmm"] > 1030]
        else:
            c925, cam1, cpm = (), (), ()
        sold_today: set[str] = set()

        def _enter(cl: Any) -> None:
            nonlocal cash80, cash120
            for ch in cl:
                if len(open80) >= max_slots:
                    break
                c6 = ch["c6"]
                if blk_set and (dt, c6) in blk_set:
                    continue
                if c6 in sold_today or any(p["c6"] == c6 for p in open80):
                    continue
                rem = max_slots - len(open80)
                a80 = cash80 / rem if rem > 1 else cash80
                a120 = cash120 / rem if rem > 1 else cash120
                cash80 -= a80; cash120 -= a120
                m80 = ch.get("_m80")
                if m80 is None:
                    sc_c = stk[c6]
                    m80 = we.build_trade_mtm_map(sc_c, dt, ch["buy_px"], ch["exit_date"], ch["net_ret_080"])
                    m120 = we.build_trade_mtm_map(sc_c, dt, ch["buy_px"], ch["exit_date"], ch["net_ret_120"])
                    ch["_m80"], ch["_m120"] = m80, m120
                else:
                    m120 = ch["_m120"]
                open80.append({"c6": c6, "ed": ch["exit_date"], "eh": ch["exit_hhmm"], "val": a80, "m": m80})
                open120.append({"c6": c6, "ed": ch["exit_date"], "eh": ch["exit_hhmm"], "val": a120, "m": m120})
                taken.append(ch)

        def _exit_before_hh(hh_cut: int) -> None:
            nonlocal cash80, cash120, open80, open120
            if not open80:
                return
            s80_l, s120_l = [], []
            for p80, p120 in zip(open80, open120):
                if p80["ed"] == dt and p80["eh"] <= hh_cut:
                    cash80 += p80["val"] * p80["m"].get(dt, 1.0)
                    cash120 += p120["val"] * p120["m"].get(dt, 1.0)
                    sold_today.add(p80["c6"])
                else:
                    s80_l.append(p80); s120_l.append(p120)
            open80, open120 = s80_l, s120_l

        if c925:
            _enter(c925)
        _exit_before_hh(925)
        if cam1:
            _enter(cam1)
        _exit_before_hh(1030)
        if cpm:
            _enter(cpm)
        if open80:
            n80_l, n120_l = [], []
            for p80, p120 in zip(open80, open120):
                v80 = p80["val"] * p80["m"].get(dt, 1.0)
                v120 = p120["val"] * p120["m"].get(dt, 1.0)
                if p80["ed"] == dt:
                    cash80 += v80; cash120 += v120
                else:
                    p80["val"] = v80; p120["val"] = v120
                    n80_l.append(p80); n120_l.append(p120)
            open80, open120 = n80_l, n120_l
        nav80[idx] = cash80 + sum(p["val"] for p in open80)
        nav120[idx] = cash120 + sum(p["val"] for p in open120)

    peak = np.maximum.accumulate(np.concatenate(([1.0], nav80)))[1:]
    mdd80 = float(np.min(nav80 / peak - 1.0) * 100.0)
    s80, s120 = float(nav80[-1]), float(nav120[-1])
    return {
        "slot_n": len(taken), "slot_80x": round(s80, 4), "slot_120x": round(s120, 4),
        "mdd80%": round(mdd80, 2), "net_ex300_x": round(s80 - hs_x, 4),
        "geo_ex300_x": round(s80 / hs_x if hs_x > 0 else s80, 4), "taken": taken,
    }


def _strip_k(by_dt: dict[str, list[dict[str, Any]]], taken: list[dict[str, Any]], cal_sp: list[str], hs_x: float, stk: dict[str, dict[str, Any]], max_slots: int, k: int) -> float:
    if len(taken) <= k:
        return 1.0
    tops = sorted(taken, key=lambda x: float(x["net_ret_080"]), reverse=True)[:k]
    blk = {(str(t["buy_date"]), str(t["c6"])) for t in tops}
    return _sim_fast_kslot(by_dt, cal_sp, hs_x, stk, max_slots, blk_set=blk)["slot_80x"]


def eval_subset_all_epochs(
    sub_df: pd.DataFrame,
    miss_dts: list[str],
    cal_slices: dict[str, tuple[list[str], float]],
    stk: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    miss_cnt = defaultdict(int)
    for d in miss_dts:
        miss_cnt[str(d)] += 1

    by_dt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if not sub_df.empty:
        for r in sub_df.to_dict("records"):
            by_dt[str(r["buy_date"])].append(r)
        for dt in by_dt:
            by_dt[dt].sort(key=lambda x: (int(x["buy_hhmm"]), -float(x["score"]), str(x["c6"])))

    out_rows: list[dict[str, Any]] = []
    for ep_lbl, lo, hi in ALL_EPOCHS:
        cal_sp, hs_x = cal_slices[ep_lbl]
        miss_n = sum(v for d, v in miss_cnt.items() if lo <= d <= hi)
        ep_df = sub_df[(sub_df["buy_date"] >= lo) & (sub_df["buy_date"] <= hi)] if not sub_df.empty else sub_df
        n = len(ep_df)
        if n == 0:
            out_rows.append({
                "epoch": ep_lbl, "n": 0, "miss_zt": int(miss_n), "miss_zt%": round(100.0 if miss_n > 0 else 0.0, 2),
                "dt_touch%": np.nan, "dt_carry%": np.nan, "cost_vs_open%": np.nan,
                "wr%": np.nan, "avg80%": np.nan, "avg120%": np.nan, "plr": np.nan, "bl7%": np.nan,
                "paired_d80_pp": np.nan, "paired_beat%": np.nan, "t0_zt%": np.nan, "t0c_to_ex80%": np.nan,
                "dew_days": 0, "dew_mean80%": np.nan, "dew_80x": 1.0, "dew_120x": 1.0, "dew_noTop5C_80x": 1.0,
                "s1_n": 0, "s1_80x": 1.0, "s1_120x": 1.0, "s1_mdd80%": 0.0, "s1_net_ex300_x": round(1.0 - hs_x, 4),
                "s1_geo_ex300_x": round(1.0 / hs_x if hs_x > 0 else 1.0, 4), "s1_stripTop1_80x": 1.0, "s1_stripTop3_80x": 1.0,
                "s2_n": 0, "s2_80x": 1.0, "s2_120x": 1.0, "s2_mdd80%": 0.0, "s2_net_ex300_x": round(1.0 - hs_x, 4),
                "s2_stripTop1_80x": 1.0, "s2_stripTop3_80x": 1.0, "hs300_x": round(hs_x, 4),
            })
            continue

        r80 = ep_df["net_ret_080"].to_numpy(float)
        r120 = ep_df["net_ret_120"].to_numpy(float)
        wins, losses = r80[r80 > 0], r80[r80 <= 0]
        plr = float(wins.mean() / abs(losses.mean())) if (len(wins) > 0 and len(losses) > 0 and losses.mean() < 0) else (99.9 if len(wins) > 0 else 0.0)
        grp = ep_df.groupby("buy_date", sort=True).agg(cnt=("c6", "count"), r80=("net_ret_080", "mean"), r120=("net_ret_120", "mean")).reset_index()
        dew80 = float(np.prod(1.0 + grp["r80"].to_numpy(float)))
        dew120 = float(np.prod(1.0 + grp["r120"].to_numpy(float)))
        grp_nt5 = grp.sort_values(["cnt", "r80"], ascending=[False, False]).iloc[5:] if len(grp) > 5 else grp.iloc[0:0]
        dew_nt5 = float(np.prod(1.0 + grp_nt5["r80"].to_numpy(float))) if not grp_nt5.empty else 1.0

        s1 = _sim_fast_kslot(by_dt, cal_sp, hs_x, stk, 1)
        s2 = _sim_fast_kslot(by_dt, cal_sp, hs_x, stk, 2)
        s1_st1 = _strip_k(by_dt, s1["taken"], cal_sp, hs_x, stk, 1, 1)
        s1_st3 = _strip_k(by_dt, s1["taken"], cal_sp, hs_x, stk, 1, 3)
        s2_st1 = _strip_k(by_dt, s2["taken"], cal_sp, hs_x, stk, 2, 1)
        s2_st3 = _strip_k(by_dt, s2["taken"], cal_sp, hs_x, stk, 2, 3)
        p_diff = ep_df["paired_d80"].dropna().to_numpy(float)
        out_rows.append({
            "epoch": ep_lbl, "n": int(n), "miss_zt": int(miss_n), "miss_zt%": round(miss_n / max(1, n + miss_n) * 100.0, 2),
            "dt_touch%": round(float(ep_df["dt_touch"].mean() * 100.0), 2),
            "dt_carry%": round(float(ep_df["dt_carry"].mean() * 100.0), 2),
            "cost_vs_open%": round(float(ep_df["cost_vs_open"].mean() * 100.0), 2),
            "wr%": round(float((r80 > 0).mean() * 100.0), 1),
            "avg80%": round(float(r80.mean() * 100.0), 2), "avg120%": round(float(r120.mean() * 100.0), 2),
            "plr": round(plr, 2), "bl7%": round(float((r80 < -0.07).mean() * 100.0), 1),
            "paired_d80_pp": round(float(p_diff.mean() * 100.0), 2) if len(p_diff) else np.nan,
            "paired_beat%": round(float((p_diff > 0).mean() * 100.0), 1) if len(p_diff) else np.nan,
            "t0_zt%": round(float(ep_df["t0_zt"].mean() * 100.0), 2),
            "t0c_to_ex80%": round(float(ep_df["t0_c_to_ex80"].mean() * 100.0), 2),
            "dew_days": int(len(grp)), "dew_mean80%": round(float(grp["r80"].mean() * 100.0), 2),
            "dew_80x": round(dew80, 4), "dew_120x": round(dew120, 4), "dew_noTop5C_80x": round(dew_nt5, 4),
            "s1_n": s1["slot_n"], "s1_80x": s1["slot_80x"], "s1_120x": s1["slot_120x"], "s1_mdd80%": s1["mdd80%"],
            "s1_net_ex300_x": s1["net_ex300_x"], "s1_geo_ex300_x": s1["geo_ex300_x"],
            "s1_stripTop1_80x": s1_st1, "s1_stripTop3_80x": s1_st3,
            "s2_n": s2["slot_n"], "s2_80x": s2["slot_80x"], "s2_120x": s2["slot_120x"], "s2_mdd80%": s2["mdd80%"],
            "s2_net_ex300_x": s2["net_ex300_x"], "s2_stripTop1_80x": s2_st1, "s2_stripTop3_80x": s2_st3,
            "hs300_x": round(hs_x, 4),
        })
    return out_rows
