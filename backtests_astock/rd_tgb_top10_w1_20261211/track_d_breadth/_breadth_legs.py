#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_breadth_legs.py — Isolated single-leg evaluation & dropped-trade anatomy helper."""
from __future__ import annotations

import sys
from typing import Any, Callable

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from _breadth_common import OUT_DIR, calc_trade_anatomy, fee80_to_120

GATE_SPECS: list[tuple[str, Callable[[pd.DataFrame], pd.Series]]] = [
    ("00_BASE", lambda d: pd.Series(True, index=d.index)),
    ("V_lt25", lambda d: d["t1_adv_pct"] >= 25.0),
    ("V_lt30", lambda d: d["t1_adv_pct"] >= 30.0),
    ("V_lt35", lambda d: d["t1_adv_pct"] >= 35.0),
    ("V_lt37", lambda d: d["t1_adv_pct"] >= 37.0),
    ("V_lt40", lambda d: d["t1_adv_pct"] >= 40.0),
    ("V_lt45", lambda d: d["t1_adv_pct"] >= 45.0),
    ("V_2d_lt37", lambda d: ~((d["t1_adv_pct"] < 37.0) & (d["t2_adv_pct"] < 37.0))),
    ("V_3dma_lt40", lambda d: ~(d["t1_adv_3d_ma"] < 40.0)),
    ("V_2d_lt35", lambda d: ~((d["t1_adv_pct"] < 35.0) & (d["t2_adv_pct"] < 35.0))),
    ("V_1d_drop35", lambda d: ~((d["t1_adv_pct"] < 35.0) & (d["t2_adv_pct"] >= 50.0))),
    ("REV_ge65", lambda d: d["t1_adv_pct"] < 65.0),
    ("REV_ge70", lambda d: d["t1_adv_pct"] < 70.0),
]

SUB_EPOCHS = [
    ("21_23_IS", "2021-01-04", "2023-12-31"),
    ("24_25_VAL", "2024-01-01", "2025-12-31"),
    ("26_OOS", "2026-01-01", "2026-12-03"),
    ("21_24", "2021-01-04", "2024-12-31"),
    ("2025", "2025-01-01", "2025-12-31"),
    ("ALL", "2021-01-04", "2026-12-03"),
]


def load_breadth_lu() -> pd.DataFrame:
    return pd.read_parquet(OUT_DIR / "gate0_daily_panel.parquet")[
        ["date", "t1_adv_pct", "t2_adv_pct", "t1_adv_3d_ma"]
    ].rename(columns={"date": "buy_date"})


def attach_breadth(df: pd.DataFrame, b_lu: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    d = df.copy()
    d["buy_date"] = d["buy_date"].astype(str).str[:10]
    for c in ("t1_adv_pct", "t2_adv_pct", "t1_adv_3d_ma"):
        if c in d.columns:
            d.drop(columns=[c], inplace=True)
    return d.merge(b_lu, on="buy_date", how="left")


def eval_isolated_leg(
    fe: Any, jwc: Any, base: dict[str, Any], leg_name: str,
    df_cand_fn: Callable[[pd.Series | None], pd.DataFrame],
    b_lu: pd.DataFrame, lo_dt: str, hi_dt: str = "2026-12-03",
    apply_zdjk: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run isolated single-leg evaluation & dropped-trade anatomy across all breadth gates."""
    rp = base["raw_pit"]
    cal = [d for d in base["cal_all"] if lo_dt <= d <= hi_dt]
    pm_safe = {**base["pm_l"], "s_abn12": 99.0, "s_5ban": 0.1, "s_duli_20cm": 0.2}
    rk = jwc.make_joint_rank_key(pm_safe, base["sp_l"], "arch_a")
    df_base = attach_breadth(df_cand_fn(None), b_lu)
    rb = fe.run_daybyday_forward_mirror(
        base["assets"], df_base, rk, cal, base["prev_all"], rp["hs300_map"], "080",
        zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=apply_zdjk,
        apply_u6_5ban_amt=False, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"],
    )
    t_base = rb["tdf"]
    b_keys = {(str(r.buy_date)[:10], str(r.code6).zfill(6)): float(r.net_ret) for r in t_base.itertuples(index=False)} if not t_base.empty else {}
    raw_b = df_base[~df_base["is_untrig"].fillna(False)].copy() if "is_untrig" in df_base.columns else df_base.copy()
    perf_rows, drop_rows = [], []

    for gname, keep_fn in GATE_SPECS:
        keep_s = keep_fn(b_lu.set_index("buy_date")).reindex(cal).fillna(True)
        df_v = attach_breadth(df_cand_fn(keep_s), b_lu)
        rv = fe.run_daybyday_forward_mirror(
            base["assets"], df_v, rk, cal, base["prev_all"], rp["hs300_map"], "080",
            zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=apply_zdjk,
            apply_u6_5ban_amt=False, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"],
        )
        tv = rv["tdf"]
        v_keys = {(str(r.buy_date)[:10], str(r.code6).zfill(6)): float(r.net_ret) for r in tv.itertuples(index=False)} if not tv.empty else {}
        dr_keys = sorted(set(b_keys) - set(v_keys))
        ad_keys = sorted(set(v_keys) - set(b_keys))

        # Raw dropped candidates (direct signal mask check on baseline pool)
        raw_keep = keep_fn(raw_b).fillna(True).to_numpy(bool)
        raw_drop = raw_b[~raw_keep]

        rec: dict[str, Any] = {"leg": leg_name, "gate": gname, "exec_drop_n": len(dr_keys), "exec_add_n": len(ad_keys), "raw_drop_n": int(len(raw_drop))}
        for ep, elo, ehi in SUB_EPOCHS:
            if ehi < lo_dt:
                continue
            lo_e = max(elo, lo_dt)
            mt = fe.calc_full_d15_metrics(rv["dr"], rv["dr"], rv["c300"], tv, rv["cal"], lo_e, ehi)
            r120 = fee80_to_120(tv[(tv["buy_date"] >= lo_e) & (tv["buy_date"] <= ehi)]["net_ret"].to_numpy(float)) if not tv.empty else np.zeros(0)
            rec[f"{ep}_n"] = mt["n"]; rec[f"{ep}_wr%"] = mt["wr%"]; rec[f"{ep}_avg%"] = mt["avg_ret%"]
            rec[f"{ep}_80x"] = mt["nav_80x"]; rec[f"{ep}_120x"] = round(float(np.prod(1.0 + r120)), 2) if len(r120) else 1.0
            rec[f"{ep}_ex300x"] = mt["geo_ex300_x"]; rec[f"{ep}_mdd%"] = mt["mdd%"]; rec[f"{ep}_plr"] = mt["plr"]; rec[f"{ep}_bl7%"] = mt["big_loss_lt7%"]
            dr_ep = np.array([b_keys[k] for k in dr_keys if lo_e <= k[0] <= ehi], dtype=float)
            ad_ep = np.array([v_keys[k] for k in ad_keys if lo_e <= k[0] <= ehi], dtype=float)
            rd_ep = raw_drop[(raw_drop["buy_date"] >= lo_e) & (raw_drop["buy_date"] <= ehi)]["net_ret"].to_numpy(float) if not raw_drop.empty else np.zeros(0)
            ad_r = calc_trade_anatomy(dr_ep, "exec_drop")
            aa_r = calc_trade_anatomy(ad_ep, "exec_add")
            ar_r = calc_trade_anatomy(rd_ep, "raw_drop")
            drop_rows.append({
                "leg": leg_name, "gate": gname, "epoch": ep,
                "exec_drop_n": ad_r["n"], "exec_drop_wr%": ad_r["wr%"], "exec_drop_mean%": ad_r["mean%"], "exec_drop_med%": ad_r["med%"], "exec_drop_bl7%": ad_r["bl7%"],
                "exec_add_n": aa_r["n"], "exec_add_wr%": aa_r["wr%"], "exec_add_mean%": aa_r["mean%"],
                "raw_drop_n": ar_r["n"], "raw_drop_wr%": ar_r["wr%"], "raw_drop_mean%": ar_r["mean%"], "raw_drop_med%": ar_r["med%"], "raw_drop_bl7%": ar_r["bl7%"],
            })
        perf_rows.append(rec)
    return perf_rows, drop_rows
