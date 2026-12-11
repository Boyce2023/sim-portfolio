#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_gate1_fullmarket_breadth.py — Gate 1 Unbiased Full-Market Scan across 10cm/20cm ladders."""
from __future__ import annotations

import sys
from typing import Any, Callable

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from _breadth_common import OUT_DIR, SIM, fee80_to_120, load_hs300

if str(SIM / "factor_lab") not in sys.path:
    sys.path.insert(0, str(SIM / "factor_lab"))

from _kit_core import d15_eval, load_sfc  # noqa: E402
from _kit_gate1 import build_unbiased_board_transitions  # noqa: E402


def build_or_load_fm() -> pd.DataFrame:
    cache_pq = OUT_DIR / "_cache_gate1_fm.parquet"
    if cache_pq.exists():
        fm = pd.read_parquet(cache_pq)
    else:
        sfc = load_sfc([], mkts=("SH10", "SZ10", "20cm"))
        fm = build_unbiased_board_transitions(sfc, [], lo_dt="2021-02-01", hi_dt="2026-12-10")
        fm.to_parquet(cache_pq, index=False)
    panel = pd.read_parquet(OUT_DIR / "gate0_daily_panel.parquet")[
        ["date", "t1_adv_pct", "t2_adv_pct", "t1_adv_3d_ma", "light_5", "t1_ice_3d_max", "t1_mkt_amt_t"]
    ]
    return fm.merge(panel, left_on="buy_date", right_on="date", how="left")


def eval_slice(df: pd.DataFrame, c300: dict[str, float], d2prev: dict[str, str], label: str) -> dict[str, Any]:
    st = d15_eval(df, c300, d2prev, label)
    if df.empty:
        return {**st, "dew120%": np.nan, "raw_med80%": np.nan, "indep_dew%": np.nan, "ex_top5_dew%": np.nan, "nav120x": 1.0}
    r80 = df["net_ret"].to_numpy(float)
    r120 = fee80_to_120(r80)
    df_tmp = df[["buy_date"]].copy()
    df_tmp["r120"] = r120
    dew120 = float(df_tmp.groupby("buy_date")["r120"].mean().mean() * 100.0)
    sub_ind = df[df["d0_c3_ret"] > -0.015]
    ind_dew = float(sub_ind.groupby("buy_date")["net_ret"].mean().mean() * 100.0) if not sub_ind.empty else np.nan
    top5_dts = set(df["buy_date"].value_counts().head(5).index)
    sub_x5 = df[~df["buy_date"].isin(top5_dts)]
    x5_dew = float(sub_x5.groupby("buy_date")["net_ret"].mean().mean() * 100.0) if not sub_x5.empty else np.nan
    df120 = df.copy()
    df120["net_ret"] = r120
    st120 = d15_eval(df120, c300, d2prev, label + "_120")
    return {
        **st,
        "dew120%": round(dew120, 2),
        "raw_med80%": round(float(np.median(r80) * 100.0), 2),
        "indep_dew%": round(ind_dew, 2) if np.isfinite(ind_dew) else np.nan,
        "ex_top5_dew%": round(x5_dew, 2) if np.isfinite(x5_dew) else np.nan,
        "nav120x": st120["nav80x"],
    }


def run_gate1() -> None:
    fm = build_or_load_fm()
    fm = fm[fm["t1_adv_pct"].notna()].copy()
    c300, d2prev, _ = load_hs300()

    b_disjoint: list[tuple[str, Callable[[pd.DataFrame], pd.Series]]] = [
        ("D01_lt20", lambda d: d["t1_adv_pct"] < 20.0),
        ("D02_20_30", lambda d: d["t1_adv_pct"].between(20.0, 29.9999)),
        ("D03_30_35", lambda d: d["t1_adv_pct"].between(30.0, 34.9999)),
        ("D04_35_40", lambda d: d["t1_adv_pct"].between(35.0, 39.9999)),
        ("D05_40_50", lambda d: d["t1_adv_pct"].between(40.0, 49.9999)),
        ("D06_50_70", lambda d: d["t1_adv_pct"].between(50.0, 69.9999)),
        ("D07_ge70", lambda d: d["t1_adv_pct"] >= 70.0),
    ]
    b_gates: list[tuple[str, Callable[[pd.DataFrame], pd.Series]]] = [
        ("G01_lt25", lambda d: d["t1_adv_pct"] < 25.0),
        ("G02_lt30", lambda d: d["t1_adv_pct"] < 30.0),
        ("G03_lt35", lambda d: d["t1_adv_pct"] < 35.0),
        ("G04_lt37", lambda d: d["t1_adv_pct"] < 37.0),
        ("G05_lt40", lambda d: d["t1_adv_pct"] < 40.0),
        ("G06_lt45", lambda d: d["t1_adv_pct"] < 45.0),
        ("G07_ge40", lambda d: d["t1_adv_pct"] >= 40.0),
        ("G08_2d_lt37", lambda d: (d["t1_adv_pct"] < 37.0) & (d["t2_adv_pct"] < 37.0)),
        ("G09_3dma_lt40", lambda d: d["t1_adv_3d_ma"] < 40.0),
        ("G10_1d_drop35", lambda d: (d["t1_adv_pct"] < 35.0) & (d["t2_adv_pct"] >= 50.0)),
        ("G11_2d_decay35", lambda d: (d["t1_adv_pct"] < 35.0) & (d["t2_adv_pct"] < 35.0)),
    ]
    archetypes = [
        ("ALL_10CM", fm[~fm["is_20"]]),
        ("10cm_1进2", fm[fm["grp"] == "10cm_1进2"]),
        ("10cm_1进2_首阴反包", fm[(fm["grp"] == "10cm_1进2") & fm["d0_prev_zt"]]),
        ("10cm_2进3", fm[fm["grp"] == "10cm_2进3"]),
        ("10cm_3进4", fm[fm["grp"] == "10cm_3进4"]),
        ("10cm_4进5+", fm[fm["grp"] == "10cm_4进5+"]),
        ("ALL_20CM", fm[fm["is_20"]]),
        ("20cm_1进2", fm[fm["grp"] == "20cm_1进2"]),
        ("20cm_2板+", fm[fm["grp"] == "20cm_2板+"]),
    ]
    epochs = [
        ("21_23_IS", "2021-01-04", "2023-12-31"), ("24_25_VAL", "2024-01-01", "2025-12-31"),
        ("26_OOS", "2026-01-01", "2026-12-10"), ("21_24", "2021-01-04", "2024-12-31"),
        ("25_26", "2025-01-01", "2026-12-10"), ("5Y", "2021-01-04", "2026-12-10"),
    ]
    rows = []
    for gname, gdf in archetypes:
        for ep, lo, hi in epochs:
            se = gdf[(gdf["buy_date"] >= lo) & (gdf["buy_date"] <= hi)]
            st_b = eval_slice(se, c300, d2prev, f"{gname}|{ep}|BASE")
            b_dew = float(st_b.get("dew_avg%", 0.0) or 0.0)
            b_ind = float(st_b.get("indep_dew%", 0.0) or 0.0)
            b_x5 = float(st_b.get("ex_top5_dew%", 0.0) or 0.0)
            rows.append({"grp": gname, "epoch": ep, "kind": "BASE", "bucket": "BASE", **st_b, "dew_sp_pp": 0.0, "indep_sp_pp": 0.0, "ex5_sp_pp": 0.0})
            for knd, bks in [("DISJOINT", b_disjoint), ("GATE", b_gates)]:
                for bnm, fn in bks:
                    sub = se[fn(se).fillna(False).to_numpy(bool)]
                    st = eval_slice(sub, c300, d2prev, f"{gname}|{ep}|{bnm}")
                    dew = float(st.get("dew_avg%", np.nan)) if st["n_raw"] > 0 else np.nan
                    ind = float(st.get("indep_dew%", np.nan)) if st["n_raw"] > 0 else np.nan
                    x5 = float(st.get("ex_top5_dew%", np.nan)) if st["n_raw"] > 0 else np.nan
                    rows.append({
                        "grp": gname, "epoch": ep, "kind": knd, "bucket": bnm, **st,
                        "dew_sp_pp": round(dew - b_dew, 2) if np.isfinite(dew) else np.nan,
                        "indep_sp_pp": round(ind - b_ind, 2) if np.isfinite(ind) else np.nan,
                        "ex5_sp_pp": round(x5 - b_x5, 2) if np.isfinite(x5) else np.nan,
                    })
    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_DIR / "gate1_fullmarket_breadth.csv", index=False)
    print(f"[Gate 1 DONE] fm_rows={len(fm)}, summary_rows={len(out_df)}")


if __name__ == "__main__":
    run_gate1()
