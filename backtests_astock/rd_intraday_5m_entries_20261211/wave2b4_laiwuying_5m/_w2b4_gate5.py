#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2b4_gate5.py — Gate 5 S4.5 empty-day & multi-day hold injection into _cache_joint.pkl."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import _w2b4_data as wd  # noqa: E402
import _w2b4_exits_and_eval as we  # noqa: E402

if str(wd.JW_DIR) not in sys.path:
    sys.path.insert(0, str(wd.JW_DIR))
import _jw_common as jwc  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _jw_eval as jwe  # noqa: E402

LIST1_FLAGS = {"G_A4_18", "L4_F05_sr", "L4_F08_yz20", "L2_rk_slope", "S34_pos20_50"}


def make_gate5_rk(pm: dict[str, float], sp: dict[str, float]):
    base_rk = jwc.make_joint_rank_key(pm, sp, "arch_a")

    def _rk(r: dict[str, Any], dt: str = "", m: Any = None) -> tuple:
        sid = str(r["sid"])
        if sid.startswith("s_intra_"):
            return (2, int(r["buy_hhmm"]), float(r.get("intra_prio", 50.0)), -float(r.get("score", 0.0)), str(r["code6"]))
        k = base_rk(r, dt, m)
        return (int(k[0]),) + k[1:]

    return _rk


def s45_busy_dates(df_base: pd.DataFrame, tdf_base: pd.DataFrame, cal: list[str], prev_map: dict[str, str], zdjk_fn: Any, apply_zdjk: bool, apply_u6: bool, mkt_amt_map: dict[str, float]) -> set[str]:
    busy: set[str] = set()
    by_dt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in df_base.to_dict("records"):
        by_dt[str(r["buy_date"])[:10]].append(r)
    for buy_d in cal:
        prev_td = prev_map.get(buy_d, "")
        for r in by_dt.get(buy_d, ()):
            sd_raw = r.get("sig_date")
            sd = str(sd_raw)[:10] if (sd_raw is not None and pd.notna(sd_raw) and str(sd_raw)[:4].isdigit()) else prev_td
            if apply_zdjk and zdjk_fn is not None and zdjk_fn(sd, buy_d, str(r["code6"])):
                continue
            if apply_u6 and str(r["sid"]) == "s_5ban" and mkt_amt_map.get(sd, 0.0) >= 2.2:
                continue
            busy.add(buy_d)
            break
    if not tdf_base.empty:
        fg = tdf_base[tdf_base["sid"] == "s_fangong"]
        for r in fg.itertuples(index=False):
            busy.update(pd.date_range(str(r.buy_date)[:10], str(r.exit_date)[:10]).strftime("%Y-%m-%d").tolist())
    return busy


def to_gate5_rows(sub_df: pd.DataFrame, stk: dict[str, dict[str, Any]], tag_sid: str) -> pd.DataFrame:
    if sub_df.empty:
        return pd.DataFrame()
    rows = []
    for r in sub_df.itertuples(index=False):
        c6, bd, ed = str(r.c6).zfill(6), str(r.buy_date)[:10], str(r.exit_date)[:10]
        mtm_map = we.build_trade_mtm_map(stk[c6], bd, float(r.buy_px), ed, float(r.net_ret_080))
        mtm_pairs = [[d, float(v)] for d, v in mtm_map.items()]
        rows.append({
            "buy_date": bd, "buy_hhmm": int(r.buy_hhmm),
            "exit_date": ed, "exit_hhmm": int(r.exit_hhmm),
            "code6": c6, "name": str(r.name),
            "sid": f"s_intra_{tag_sid}", "strategy": f"intra_{r.node_rule}",
            "tier": f"{r.node_rule}_{r.exit_rule}", "leg": tag_sid,
            "score": float(r.score), "net_ret": float(r.net_ret_080),
            "is_untrig": False, "mtm_pairs_json": json.dumps(mtm_pairs),
            "tie_amt_bps": float(r.t1_amt_yi), "sig_date": str(r.sig_date)[:10],
            "mkt_ice_3d_max": np.nan, "is_wide": True, "k_wide": 1, "k_nec": 1,
            "wide_tags": f"{r.node_rule}|{r.exit_rule}", "intra_prio": 50.0,
        })
    return pd.DataFrame(rows)


def _calc_120bps_nav(r_res: dict[str, Any], lo: str, hi: str) -> tuple[float, float]:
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


def eval_gate5_scenario(
    tag: str, base: dict[str, Any], b2_nar: pd.DataFrame, b3_nar: pd.DataFrame,
    base_r2: dict[str, Any], base_r3: dict[str, Any],
    busy2: set[str], busy3: set[str], df_intra: pd.DataFrame, empty_only: bool = True,
) -> dict[str, Any]:
    rp = base["raw_pit"]
    if df_intra.empty:
        v2, v3 = b2_nar.copy(), b3_nar.copy()
    else:
        di2 = df_intra[df_intra["buy_date"] < "2025-01-01"].copy()
        di3 = df_intra[df_intra["buy_date"] >= "2025-01-01"].copy()
        if empty_only:
            di2 = di2[~di2["buy_date"].isin(busy2)].copy()
            di3 = di3[~di3["buy_date"].isin(busy3)].copy()
        v2 = pd.concat([b2_nar, di2], ignore_index=True) if not di2.empty else b2_nar.copy()
        v3 = pd.concat([b3_nar, di3], ignore_index=True) if not di3.empty else b3_nar.copy()

    rk2 = make_gate5_rk(base["pm_h"], base["sp_h"])
    rk3 = make_gate5_rk(base["pm_l"], base["sp_l"])
    r2 = fe.run_daybyday_forward_mirror(base["assets"], v2, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    r3 = fe.run_daybyday_forward_mirror(base["assets"], v3, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])

    m2 = fe.calc_full_d15_metrics(r2["dr"], r2["dr"], r2["c300"], r2["tdf"], r2["cal"], "2021-11-16", "2024-12-31")
    m3 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2025-02-13", "2026-12-03")
    m26 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2026-01-01", "2026-12-03")
    lk2 = jwe._strip_luck_joint(base["assets"], b2_nar, base_r2["tdf"], v2, r2["tdf"], rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], base["zdjk_fn"], False, False, rp["mkt_amt_t"], rp["ice_3d_max"], False)
    lk3 = jwe._strip_luck_joint(base["assets"], b3_nar, base_r3["tdf"], v3, r3["tdf"], rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], base["zdjk_fn"], True, True, rp["mkt_amt_t"], rp["ice_3d_max"], True)
    m2_120, _ = _calc_120bps_nav(r2, "2021-11-16", "2024-12-31")
    m3_120, _ = _calc_120bps_nav(r3, "2025-02-13", "2026-12-03")
    o26_120, _ = _calc_120bps_nav(r3, "2026-01-01", "2026-12-03")
    in2 = int(r2["tdf"]["sid"].astype(str).str.startswith("s_intra_").sum()) if not r2["tdf"].empty else 0
    in3 = int(r3["tdf"]["sid"].astype(str).str.startswith("s_intra_").sum()) if not r3["tdf"].empty else 0
    in26 = int((r3["tdf"]["sid"].astype(str).str.startswith("s_intra_") & (r3["tdf"]["buy_date"] >= "2026-01-01")).sum()) if not r3["tdf"].empty else 0
    c_m2 = round(float(np.corrcoef(base_r2["dr"], r2["dr"])[0, 1]), 4)
    c_m3 = round(float(np.corrcoef(base_r3["dr"], r3["dr"])[0, 1]), 4)
    return {
        "tag": tag, "empty_only": empty_only,
        "m2_n": m2["n"], "m2_in": in2, "m2_wr%": m2["wr%"], "m2_80x": m2["nav_80x"], "m2_120x": m2_120, "m2_mdd%": m2["mdd%"], "m2_stCasc": lk2["stripCasc_80x"], "m2_stTop1": lk2["stripTop1_80x"], "corr_m2": c_m2,
        "m3_n": m3["n"], "m3_in": in3, "m3_wr%": m3["wr%"], "m3_80x": m3["nav_80x"], "m3_120x": m3_120, "m3_mdd%": m3["mdd%"], "m3_stCasc": lk3["stripCasc_80x"], "m3_stTop1": lk3["stripTop1_80x"], "corr_m3": c_m3,
        "o26_n": m26["n"], "o26_in": in26, "o26_wr%": m26["wr%"], "o26_80x": m26["nav_80x"], "o26_120x": o26_120, "o26_mdd%": m26["mdd%"],
    }
