#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_s7b_common.py — Shared constants, daily loader, and S4.2 single-slot/top1 metrics."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_s42_zsxq_pit_theme_audit_20261207"
AUDIT_DIR = SIM / "backtests_astock/rd_v25_overfitting_audit_20261203"
S42_BUNDLE_PKL = SIM / "backtests_astock/rd_s42_mainline_table2_ladder_audit_20261204/_cache/s42_pools_bundle.pkl"
REBUILD_PKL = SIM / "backtests_astock/rd_v25_redlight_rebuild_20261203/_cache/rebuild_assets_full.pkl"
TRIB_PKL = SIM / "backtests_astock/rd_v25_all7_human_factor_tribunal_20261203/_cache/tribunal_precomp.pkl"
KPL_OLD = SIM / "data/kpl_plates_2018_2026_merged.jsonl"
KPL_NEW = OUT_DIR / "_cache/kpl_plates_2018_2026_zsxq_upgraded_pit.jsonl"
CUTOFF = "2025-02-14"

EPOCHS = [
    ("full_5y", "2021-11-16", "2026-12-03"),
    ("pre_cutoff", "2021-11-16", "2025-02-13"),
    ("last_2y", "2025-02-14", "2026-12-03"),
    ("y2025_2y", "2025-02-14", "2025-12-31"),
    ("y2026", "2026-01-01", "2026-12-03"),
]


def load_kpl_days(kpl_path: Path, max_dt: str = "2026-12-03") -> dict[str, list[dict[str, Any]]]:
    """Load KPL JSONL strictly <= max_dt mapping date -> plates list."""
    out: dict[str, list[dict[str, Any]]] = {}
    with open(kpl_path, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            d = json.loads(ln)
            dt = str(d.get("date", ""))[:10]
            pls = d.get("plates", [])
            if dt and dt <= max_dt and pls:
                out[dt] = pls
    return out


def load_daily_ashare(start_dt: str = "2017-08-01", end_dt: str = "2026-12-03") -> pd.DataFrame:
    """Load 00/60 active + delisted daily bars strictly <= end_dt with exact adjf pre_c & streak."""
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "turn", "oshare"]
    flt = (ds.field("date") >= pd.Timestamp(start_dt)) & (ds.field("date") <= pd.Timestamp(end_dt))
    parts = [ds.dataset(SIM / "data/cn_hk_price_db/a_daily.parquet", format="parquet").scanner(columns=cols, filter=flt).to_table().to_pandas()]
    dl_p = SIM / "data/cn_hk_price_db/a_delisted_daily.parquet"
    if dl_p.exists():
        parts.append(ds.dataset(dl_p, format="parquet").scanner(columns=cols, filter=flt).to_table().to_pandas())
    df = pd.concat(parts, ignore_index=True)
    df["c6"] = df["ticker"].astype(str).str[:6]
    df = df[df["c6"].str.startswith(("00", "60")) & (~df["ticker"].astype(str).str.endswith(".BJ"))].copy()
    df["dt_str"] = df["date"].dt.strftime("%Y-%m-%d")
    df = df[df["dt_str"] <= end_dt].sort_values(["c6", "dt_str"]).drop_duplicates(["c6", "dt_str"], keep="first").reset_index(drop=True)
    df["adjf"] = np.where((df["close"] > 0) & df["adj_close"].notna() & (df["adj_close"] > 0), df["adj_close"] / df["close"], 1.0)
    g = df.groupby("c6", sort=False)
    df["pre_c"] = g["close"].shift(1) * g["adjf"].shift(1) / df["adjf"]
    df["pct"] = df["close"] / df["pre_c"] - 1.0
    df["o_pct"] = df["open"] / df["pre_c"] - 1.0
    df["h_pct"] = df["high"] / df["pre_c"] - 1.0
    df["l_pct"] = df["low"] / df["pre_c"] - 1.0
    df["mcap"] = df["close"] * df["oshare"] / 1e8
    df["to"] = df["turn"] * 100.0
    df["zt_px"] = np.floor(df["pre_c"] * 1.10 * 100.0 + 0.5) / 100.0
    df["dt_px"] = np.floor(df["pre_c"] * 0.90 * 100.0 + 0.5) / 100.0
    df["is_zt"] = (df["close"] >= df["zt_px"] - 0.01) & (df["pct"] >= 0.095) & (df["pre_c"] > 0)
    df["is_dt"] = (df["close"] <= df["dt_px"] + 0.01) & (df["pct"] <= -0.095) & (df["pre_c"] > 0)
    df["touch_zt"] = ((df["high"] >= df["zt_px"] - 0.01) | (df["h_pct"] >= 0.098)) & (df["pre_c"] > 0)
    df["is_yizi"] = df["is_zt"] & (df["open"] >= df["zt_px"] - 0.01) & (df["low"] >= df["zt_px"] - 0.01)
    df["is_yizi_dt"] = df["is_dt"] & (df["open"] <= df["dt_px"] + 0.01) & (df["high"] <= df["dt_px"] + 0.01)
    s_zt = df["is_zt"].astype(int)
    s_sh = g["is_zt"].shift(1).fillna(False).infer_objects(copy=False).astype(bool)
    df["streak"] = s_zt.groupby([df["c6"], (s_zt != s_sh).cumsum()]).cumsum() * s_zt
    df["is_2b_plus"] = df["streak"] >= 2
    df["prev_zt"] = g["is_zt"].shift(1).fillna(False)
    df["prev2_zt"] = g["is_zt"].shift(2).fillna(False)
    df["is_1to2_day"] = df["prev_zt"] & (~df["prev2_zt"])
    df["is_first_board"] = df["is_zt"] & (~df["prev_zt"])
    return df


def sim_single_slot_s42(sub: pd.DataFrame, strat: str, cal: list[str], c300: np.ndarray, c1k: np.ndarray) -> dict[str, Any]:
    """Exact S4.2 single-slot simulation (matching step2_run_ladder_legs_audit._simulate_ladder_single_slot)."""
    T = len(cal)
    d2i = {d: i for i, d in enumerate(cal)}
    cal_arr = np.array(cal, dtype="<U10")
    if sub.empty:
        taken = []
    else:
        rows = sub.to_dict("records")
        if strat == "1to2":
            rows.sort(key=lambda r: (r["dt"], -(r["_sc_use"] + r["sort_key_extra"][0]), r["c6"]))
        elif strat == "2to3":
            rows.sort(key=lambda r: (r["dt"], -r["_sc_use"], r["sort_key_extra"][0], r["sort_key_extra"][1], r["c6"]))
        elif strat == "3to4":
            rows.sort(key=lambda r: (r["dt"], int(r["buy_hhmm"]), -(r["_sc_use"] * 10.0 + (r["sort_key_extra"][1] if len(r["sort_key_extra"]) > 1 else 0.0) * 0.1), r["c6"]))
        else:
            rows.sort(key=lambda r: (r["dt"], -r["_sc_use"], r["c6"]))
        taken, fdt, fhh, fop = [], "", 0, False
        for r in rows:
            bd, bh = r["dt"], int(r["buy_hhmm"])
            if strat == "1to2":
                can = (not fdt) or (bd > fdt) or (bd == fdt and fop)
            elif strat in ("2to3", "3to4"):
                can = (not fdt) or (bd > fdt) or (bd == fdt and bh > fhh)
            else:
                can = (not fdt) or (bd > fdt)
            if not can:
                continue
            taken.append(r)
            fdt, fhh, fop = r["exit_dt"], int(r["exit_hhmm"]), bool(r.get("exit_at_open", False))

    m30 = np.ones(T, dtype=np.float64)
    m80 = np.ones(T, dtype=np.float64)
    for r in taken:
        pairs = r["mtm_pairs_030"]
        r30, r80 = float(r["net_ret_030"]), float(r["net_ret_080"])
        ratio_80_30 = (1.0 + r80) / max(1e-8, 1.0 + r30)
        valid_p = [(d2i[str(ds)[:10]], float(mv)) for ds, mv in pairs if str(ds)[:10] in d2i]
        for k_i, (ti, mv) in enumerate(valid_p):
            m30[ti] *= mv
            m80[ti] *= (mv * ratio_80_30 if k_i == len(valid_p) - 1 else mv)
    dr30, dr80 = m30 - 1.0, m80 - 1.0
    tdf = pd.DataFrame(taken) if taken else pd.DataFrame(columns=["dt", "c6", "name", "net_ret_030", "net_ret_080", "_sc_use"])
    top1_df = (
        sub.sort_values(
            ["dt", "_sc_use", "c6"] if strat != "1to2" else ["dt", "_sc_use", "c6"],
            ascending=[True, False, True], kind="mergesort",
        ).drop_duplicates("dt", keep="first")
        if not sub.empty else pd.DataFrame(columns=["dt", "c6", "name", "net_ret_030", "net_ret_080", "_sc_use"])
    )
    if strat == "1to2" and not sub.empty:
        s2 = sub.copy()
        s2["_rank_sv"] = s2["_sc_use"] + [x[0] for x in s2["sort_key_extra"]]
        top1_df = s2.sort_values(["dt", "_rank_sv", "c6"], ascending=[True, False, True], kind="mergesort").drop_duplicates("dt", keep="first")
    elif strat == "2to3" and not sub.empty:
        s2 = sub.copy()
        s2["_op"] = [x[0] for x in s2["sort_key_extra"]]
        s2["_pz"] = [x[1] for x in s2["sort_key_extra"]]
        top1_df = s2.sort_values(["dt", "_sc_use", "_op", "_pz", "c6"], ascending=[True, False, True, True, True], kind="mergesort").drop_duplicates("dt", keep="first")
    elif strat == "3to4" and not sub.empty:
        s2 = sub.copy()
        s2["_p34"] = [x * 10.0 + (sk[1] if len(sk) > 1 else 0.0) * 0.1 for x, sk in zip(s2["_sc_use"], s2["sort_key_extra"])]
        top1_df = s2.sort_values(["dt", "buy_hhmm", "_p34", "c6"], ascending=[True, True, False, True], kind="mergesort").drop_duplicates("dt", keep="first")

    out: dict[str, Any] = {"_picked": tdf, "_top1": top1_df}
    for ep, lo, hi in EPOCHS:
        m = (cal_arr >= lo) & (cal_arr <= hi)
        s30, s80, c3 = dr30[m], dr80[m], c300[m]
        nav30 = float(np.prod(1.0 + s30)) if len(s30) else 1.0
        nav80 = float(np.prod(1.0 + s80)) if len(s80) else 1.0
        c3_nav = float(np.prod(1.0 + c3)) if len(c3) else 1.0
        cv = np.cumprod(1.0 + s30)
        pk = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
        mdd = float(np.max((pk - cv) / np.maximum(pk, 1e-12)) * 100.0) if len(cv) else 0.0
        st = tdf[(tdf["dt"] >= lo) & (tdf["dt"] <= hi)] if not tdf.empty else tdf
        r30 = st["net_ret_030"].to_numpy(float) if not st.empty else np.array([])
        r80 = st["net_ret_080"].to_numpy(float) if not st.empty else np.array([])
        sr = np.sort(r30)
        ex3 = float(np.mean(sr[:-3]) * 100.0) if len(sr) > 3 else (float(np.mean(sr) * 100.0) if len(sr) else 0.0)
        tp = top1_df[(top1_df["dt"] >= lo) & (top1_df["dt"] <= hi)] if not top1_df.empty else top1_df
        tr30 = tp["net_ret_030"].to_numpy(float) if not tp.empty else np.array([])
        tr80 = tp["net_ret_080"].to_numpy(float) if not tp.empty else np.array([])
        out[ep] = {
            "n": int(len(r30)), "wr_pct": round(float(np.mean(r30 > 0) * 100.0), 2) if len(r30) else 0.0,
            "avg_30bps_pct": round(float(np.mean(r30) * 100.0), 3) if len(r30) else 0.0,
            "avg_80bps_pct": round(float(np.mean(r80) * 100.0), 3) if len(r80) else 0.0,
            "nav_30bps": round(nav30, 4), "nav_80bps": round(nav80, 4),
            "tr_comp_30bps": round(float(np.prod(1.0 + r30)), 4) if len(r30) else 1.0,
            "tr_comp_80bps": round(float(np.prod(1.0 + r80)), 4) if len(r80) else 1.0,
            "ex3_pct": round(ex3, 3), "mdd_pct": round(mdd, 2),
            "csi300_excess_pp": round((nav30 - c3_nav) * 100.0, 2),
            "top1_n": int(len(tr30)), "top1_wr": round(float(np.mean(tr30 > 0) * 100.0), 2) if len(tr30) else 0.0,
            "top1_avg_30": round(float(np.mean(tr30) * 100.0), 3) if len(tr30) else 0.0,
            "top1_avg_80": round(float(np.mean(tr80) * 100.0), 3) if len(tr80) else 0.0,
            "top1_x30": round(float(np.prod(1.0 + tr30)), 4) if len(tr30) else 1.0,
            "top1_x80": round(float(np.prod(1.0 + tr80)), 4) if len(tr80) else 1.0,
        }
    return out
