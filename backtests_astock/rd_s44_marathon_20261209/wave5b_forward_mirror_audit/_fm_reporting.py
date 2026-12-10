#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_fm_reporting.py — Strategy attribution, yearly/monthly tables & Wave 5A 10-day parity check."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
MAR = CUR.parent
SIM = MAR.parent.parent
S44_CAND = SIM / "scripts/s44_candidate"


def build_yearly_table(
    curves_2124: dict[str, dict[str, Any]],
    curves_2526: dict[str, dict[str, Any]],
    cal_full_2126: list[str],
    prev_all: dict[str, str],
    hs300_map: dict[str, float],
) -> pd.DataFrame:
    """Build 2021..2026 yearly NAV & HS300 comparison across M0..M4."""
    hs_prev = dict(prev_all)
    if "2020-12-31" in hs300_map:
        hs_prev["2021-01-04"] = "2020-12-31"
    rows = []
    years = ["2021", "2022", "2023", "2024", "2025", "2026"]
    for yr in years:
        lo, hi = f"{yr}-01-01", (f"{yr}-12-31" if yr < "2026" else "2026-12-03")
        dts_y = [d for d in cal_full_2126 if lo <= d <= hi]
        c3_r = np.array([
            (hs300_map[d] / hs300_map[hs_prev[d]] - 1.0)
            if (hs_prev.get(d) in hs300_map and d in hs300_map and hs300_map[hs_prev[d]] > 0)
            else 0.0
            for d in dts_y
        ])
        c3_x = float(np.prod(1.0 + c3_r))
        src = curves_2124 if yr <= "2024" else curves_2526
        for mname, pack in src.items():
            cal_m = pack["cal"]
            m_yr = (cal_m >= lo) & (cal_m <= hi)
            if not m_yr.any():
                continue
            d8 = pack["dr80"][m_yr]
            d3 = pack["dr30"][m_yr]
            nav8 = np.cumprod(1.0 + d8)
            pk = np.maximum.accumulate(np.concatenate([[1.0], nav8]))[1:]
            mdd = float(np.min(nav8 / pk - 1.0) * 100.0)
            x80, x30 = float(nav8[-1]), float(np.prod(1.0 + d3))
            tdf = pack["tdf"]
            ts = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)] if not tdf.empty else tdf
            wr = float((ts["net_ret"] > 0).mean() * 100.0) if not ts.empty else 0.0
            rows.append({
                "year": yr, "model": mname, "n": int(len(ts)),
                "nav_80x": round(x80, 2), "nav_30x": round(x30, 2),
                "ret_80%": round((x80 - 1.0) * 100.0, 2),
                "hs300_x": round(c3_x, 4), "hs300_ret%": round((c3_x - 1.0) * 100.0, 2),
                "geo_ex300_x": round(x80 / max(c3_x, 1e-9), 2),
                "arith_ex300_x": round(x80 - c3_x, 2),
                "mdd%": round(mdd, 2), "wr%": round(wr, 1),
            })
    return pd.DataFrame(rows)


def build_monthly_table_2526(
    curves_2526: dict[str, dict[str, Any]],
    cal_full_2526: list[str],
    prev_all: dict[str, str],
    hs300_map: dict[str, float],
) -> pd.DataFrame:
    """Build 2025-01..2026-12 monthly return & cumulative NAV table with Live2Y (25.02.13) & Full2Y (25.01.02) HS300 bases."""
    months = sorted({d[:7] for d in cal_full_2526 if "2025-01" <= d[:7] <= "2026-12"})
    cum_nav = {m: 1.0 for m in curves_2526}
    cum_c3_full, cum_c3_live = 1.0, 1.0
    rows = []
    for ym in months:
        dts_m = [d for d in cal_full_2526 if d[:7] == ym]
        dts_live = [d for d in dts_m if d >= "2025-02-13"]
        rc_full = float(np.prod([
            hs300_map[d] / hs300_map[prev_all[d]]
            if (prev_all.get(d) in hs300_map and d in hs300_map and hs300_map[prev_all[d]] > 0)
            else 1.0
            for d in dts_m
        ]))
        rc_live = float(np.prod([
            hs300_map[d] / hs300_map[prev_all[d]]
            if (prev_all.get(d) in hs300_map and d in hs300_map and hs300_map[prev_all[d]] > 0)
            else 1.0
            for d in dts_live
        ])) if dts_live else 1.0
        cum_c3_full *= rc_full
        cum_c3_live *= rc_live
        row: dict[str, Any] = {
            "month": ym,
            "hs300_live_m%": round((rc_live - 1.0) * 100.0, 2),
            "hs300_live_cum_x": round(cum_c3_live, 4),
            "hs300_full_m%": round((rc_full - 1.0) * 100.0, 2),
            "hs300_full_cum_x": round(cum_c3_full, 4),
        }
        for mname, pack in curves_2526.items():
            cal_m = pack["cal"]
            mask = pd.Series(cal_m).str[:7].eq(ym).to_numpy(bool)
            rm = float(np.prod(1.0 + pack["dr80"][mask])) if mask.any() else 1.0
            cum_nav[mname] *= rm
            tdf = pack["tdf"]
            nm = int((tdf["buy_date"].str[:7] == ym).sum()) if not tdf.empty else 0
            rc_use = rc_full if "Full464d" in mname else rc_live
            row[f"{mname}_n"] = nm
            row[f"{mname}_m%"] = round((rm - 1.0) * 100.0, 2)
            row[f"{mname}_cum_x"] = round(cum_nav[mname], 2)
            row[f"{mname}_ex300_m_pp"] = round((rm - rc_use) * 100.0, 2)
        rows.append(row)
    return pd.DataFrame(rows)


def build_strategy_attribution(
    models_tdf: dict[str, tuple[pd.DataFrame, float]],
    lo_dt: str = "2025-01-02",
    hi_dt: str = "2026-12-03",
) -> pd.DataFrame:
    """Compute per-strategy attribution for M3 and M4 (trades, WR%, avg80%, PLR, big_loss, geo_mult, log_share)."""
    all_sids = [
        "s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high", "s_fangong",
        "s_20cm_l1_lowopen", "s_20cm_l2_inst", "s_20cm_l4_v11",
        "s_5ban", "s_duli_20cm", "s_abn12", "s_duli_4b",
    ]
    rows = []
    for mname, (tdf_raw, tot_nav_x) in models_tdf.items():
        tdf = tdf_raw[(tdf_raw["buy_date"] >= lo_dt) & (tdf_raw["buy_date"] <= hi_dt)].copy()
        tot_log = math.log(max(tot_nav_x, 1e-9))
        for sid in all_sids:
            sub = tdf[tdf["sid"] == sid]
            if sub.empty:
                rows.append({
                    "model": mname, "window": f"{lo_dt}..{hi_dt}", "sid": sid, "n": 0,
                    "wr%": 0.0, "avg_80%": 0.0, "med_80%": 0.0, "plr": 0.0,
                    "big_loss_lt7%": 0.0, "max_win%": 0.0, "max_loss%": 0.0,
                    "comp_mult_x": 1.0, "eff_comp_x": 1.0, "log_share%": 0.0,
                })
                continue
            r = sub["net_ret"].to_numpy(float)
            w_col = sub["port_w"].to_numpy(float) if "port_w" in sub.columns else np.ones_like(r)
            r_eff = r * w_col
            w_arr, l_arr = r[r > 0], r[r <= 0]
            plr = float(w_arr.mean() / abs(l_arr.mean())) if len(w_arr) and len(l_arr) and abs(l_arr.mean()) > 1e-12 else 99.99
            comp_raw = float(np.prod(1.0 + r))
            comp_eff = float(np.prod(1.0 + r_eff))
            l_share = (math.log(max(comp_eff, 1e-9)) / tot_log * 100.0) if abs(tot_log) > 1e-9 else 0.0
            rows.append({
                "model": mname, "window": f"{lo_dt}..{hi_dt}", "sid": sid, "n": int(len(r)),
                "wr%": round(float((r > 0).mean() * 100.0), 1),
                "avg_80%": round(float(r.mean() * 100.0), 2),
                "med_80%": round(float(np.median(r) * 100.0), 2),
                "plr": round(plr, 2),
                "big_loss_lt7%": round(float((r < -0.07).mean() * 100.0), 1),
                "max_win%": round(float(r.max() * 100.0), 2),
                "max_loss%": round(float(r.min() * 100.0), 2),
                "comp_mult_x": round(comp_raw, 4),
                "eff_comp_x": round(comp_eff, 4),
                "log_share%": round(l_share, 2),
            })
    return pd.DataFrame(rows)


def check_wave5a_parity_10d(raw_pit: dict[str, Any], zd_df: pd.DataFrame) -> pd.DataFrame:
    """Compare s44_candidate/s44_rules_engine.py vs independent raw PIT computation on latest 10 trading days."""
    if not (S44_CAND / "s44_rules_engine.py").exists():
        return pd.DataFrame([{"status": "PENDING_WAVE5A", "note": "s44_rules_engine.py not found"}])
    if str(S44_CAND) not in sys.path:
        sys.path.insert(0, str(S44_CAND))
    import s44_rules_engine as s44e  # noqa: E402
    sys.path.insert(0, str(MAR / "wave1b_kol_regime_structure"))
    import h4_step1_extract as h4e  # noqa: E402
    import pyarrow.parquet as pq

    cal = raw_pit["cal_all"]
    last10_sig = cal[-10:]
    sw_map = h4e.build_sw2_pit_map(cal)
    rows = []
    for sd in last10_sig:
        bd = cal[cal.index(sd) + 1] if cal.index(sd) + 1 < len(cal) else "2026-12-10"
        ice_w5 = s44e.compute_mkt_ice_3d_max(sd)
        amt_w5 = s44e.compute_mkt_amt_t1(sd)
        sw2_w5 = s44e.compute_sw2_max_streak(sd)
        zd_w5 = s44e.load_zdjk_pit(sd, bd)

        ice_raw = int(raw_pit["ice_3d_max"][sd])
        amt_raw = round(float(raw_pit["mkt_amt_t"][sd]), 4)

        # Independent SW2 max_stk check from raw SFC_PQ + h4e sw2_map
        sfc_d = pq.read_table(
            S44_CAND.parent.parent / "data/feature_store/stock_flow_chip_pit.parquet",
            columns=["code6", "is_st", "listed_days", "streak"],
            filters=[("date", "==", sd)],
        ).to_pandas()
        sfc_d = sfc_d[(~sfc_d["is_st"].astype(bool)) & (sfc_d["listed_days"] >= 10)].copy()
        sfc_d["c6"] = sfc_d["code6"].astype(str).str.zfill(6)
        sfc_d["sw2"] = h4e.attach_sw2_array(np.array([sd] * len(sfc_d)), sfc_d["c6"].to_numpy(), sw_map)
        sw_raw = sfc_d[sfc_d["sw2"] != ""].groupby("sw2")["streak"].max().astype(int).to_dict()
        sw_raw_ge4 = {k: int(v) for k, v in sw_raw.items() if v >= 4}
        sw_w5_ge4 = dict(sw2_w5["blocked_sw2_ge4"])

        zd_w5_codes = sorted(zd_w5.keys())
        zd_raw_codes = sorted(zd_df[(zd_df["file_date"] <= sd) & (zd_df["start_date"] <= bd) & (zd_df["end_date"] >= bd)]["code6"].unique().tolist())
        rows.append({
            "sig_date": sd, "buy_date": bd,
            "w5a_ice3d": ice_w5["mkt_ice_3d_max"], "raw_ice3d": ice_raw, "ice_match": ice_w5["mkt_ice_3d_max"] == ice_raw,
            "w5a_amt_t": amt_w5["mkt_amt_t"], "raw_amt_t": amt_raw, "amt_diff": round(abs(amt_w5["mkt_amt_t"] - amt_raw), 6),
            "amt_match": abs(amt_w5["mkt_amt_t"] - amt_raw) < 1e-4,
            "w5a_sw2_ge4": json.dumps(sw_w5_ge4, ensure_ascii=False),
            "raw_sw2_ge4": json.dumps(sw_raw_ge4, ensure_ascii=False),
            "sw2_ge4_match": sw_w5_ge4 == sw_raw_ge4,
            "w5a_zdjk_n": len(zd_w5_codes), "raw_zdjk_n": len(zd_raw_codes),
            "zdjk_codes": ",".join(zd_w5_codes), "zdjk_match": zd_w5_codes == zd_raw_codes,
        })
    return pd.DataFrame(rows)
