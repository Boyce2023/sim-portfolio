#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w6_tr_ops.py — Atomic pool-transformation operators for S6.2 layered ablation."""
from __future__ import annotations

import json, sys
from typing import Any
import numpy as np
import pandas as pd

from _w6_common import RD_PREV, RD_S62, _adj, p3


def op_s1c_5y(v2: pd.DataFrame, aux: dict[str, Any]) -> pd.DataFrame:
    out = v2.copy()
    g17 = aux["g17_map"]
    for idx, r in out.iterrows():
        if str(r["sid"]) != "s_1to2":
            continue
        k = (str(r["buy_date"])[:10], str(r["code6"]).zfill(6))
        g = g17.get(k)
        if g is not None and (not bool(g.get("is_untrig", False))) and abs(float(g["net_ret_080"]) - float(r["net_ret"])) > 1e-7:
            r30, r80 = float(g["net_ret_030"]), float(g["net_ret_080"])
            ps = json.loads(g["mtm_pairs_030"]) if isinstance(g["mtm_pairs_030"], str) else list(g["mtm_pairs_030"] or [])
            if ps:
                rat = (1.0 + r80) / max(1e-8, 1.0 + r30)
                ps[-1] = [str(ps[-1][0])[:10], float(ps[-1][1]) * rat]
            out.at[idx, "net_ret"] = r80
            out.at[idx, "exit_date"] = str(g["exit_dt"])[:10]
            out.at[idx, "exit_hhmm"] = int(g["exit_hhmm"])
            out.at[idx, "mtm_pairs_json"] = json.dumps(ps)
    return out


def op_3to4_zombies(d: pd.DataFrame, aux: dict[str, Any]) -> pd.DataFrame:
    zmap = aux["z34_map"]
    dv = pd.Series([-zmap.get((str(r.buy_date)[:10], str(r.code6).zfill(6)), 0.0) for r in d.itertuples(index=False)], index=d.index)
    return _adj(d, "s_3to4", (d["sid"] == "s_3to4") & (dv != 0.0), dv, 90.0, 102.0, "3to4_S(>=102)", "3to4_A(90-101)")


def op_5ban_yizi_le2(d: pd.DataFrame, aux: dict[str, Any]) -> pd.DataFrame:
    s5 = aux["tr3"]["s_5ban"]
    bad_k = set(zip(s5.loc[s5["yizi_cnt_5b"] >= 3, "buy_date"].astype(str).str[:10], s5.loc[s5["yizi_cnt_5b"] >= 3, "code6"].astype(str).str.zfill(6)))
    drop = (d["sid"] == "s_5ban") & [((str(r.buy_date)[:10], str(r.code6).zfill(6)) in bad_k) for r in d.itertuples(index=False)]
    return d[~drop].copy().reset_index(drop=True)


def op_l4_tox_clean(v2: pd.DataFrame, v3: pd.DataFrame, ve: pd.DataFrame, aux: dict[str, Any], ctx: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    from _w3_single_leg_eval import select_l4_daily  # noqa: E402
    df_l4 = aux["df_l4"]
    evil = aux["evil_l4"]
    m_other = (
        df_l4["gate_f061"] & df_l4["gate_halt16"] & df_l4["gate_sw2"] & df_l4["gate_ice3"]
        & df_l4["gate_ov"] & df_l4["gate_b2"] & df_l4["gate_a1"] & df_l4["gate_a2"]
        & df_l4["gate_halt10"] & df_l4["gate_a3"] & df_l4["gate_a4"] & df_l4["gate_open"]
    ).to_numpy(bool)
    is_evil = np.array([(str(r.sig_date)[:10], str(r.code6).zfill(6)) in evil for r in df_l4.itertuples(index=False)], dtype=bool)
    sel_clean = select_l4_daily(df_l4, m_other & (~is_evil), df_l4["score"].to_numpy(float), "NO_PROMOTE")
    sel_base = select_l4_daily(df_l4, m_other & df_l4["gate_tox"].to_numpy(bool), df_l4["score"].to_numpy(float), "NO_PROMOTE")
    b_keys = set(zip(sel_base["buy_date"], sel_base["code6"]))
    unlocked = sel_clean[~pd.Series(list(zip(sel_clean["buy_date"], sel_clean["code6"])), index=sel_clean.index).isin(b_keys)].copy()
    if unlocked.empty:
        return v2, v3, ve
    tmpl = v3[v3["sid"] == "s_20cm_l4_v11"].iloc[0].to_dict()
    adds = []
    for r in unlocked.to_dict("records"):
        rec = dict(tmpl)
        rec.update({
            "buy_date": str(r["buy_date"])[:10], "sig_date": str(r["sig_date"])[:10], "t0_date": str(r["sig_date"])[:10],
            "buy_hhmm": int(r.get("buy_hhmm", 925)), "exit_date": str(r["exit_date"])[:10], "exit_hhmm": int(r.get("exit_hhmm", 1500)),
            "code6": str(r["code6"]).zfill(6), "name": str(r.get("name", "")), "score": float(r["score"]),
            "net_ret": float(r["net_ret"]), "is_untrig": False, "mtm_pairs_json": str(r["mtm_pairs_json"]),
            "tie_amt_bps": float(r.get("tie_amt_bps", 0.0) or 0.0), "legs_json": np.nan, "leg_details": np.nan,
        })
        adds.append(rec)
    add_df = pd.DataFrame(adds)
    def _inj(d: pd.DataFrame, lo: str, hi: str) -> pd.DataFrame:
        sub = add_df[(add_df["buy_date"] >= lo) & (add_df["buy_date"] <= hi)].copy()
        if sub.empty:
            return d
        have = set(zip(d.loc[d["sid"] == "s_20cm_l4_v11", "buy_date"].astype(str), d.loc[d["sid"] == "s_20cm_l4_v11", "code6"].astype(str)))
        sub = sub[~sub.apply(lambda x: (str(x["buy_date"]), str(x["code6"])) in have, axis=1)]
        for c in d.columns:
            if c not in sub.columns:
                sub[c] = np.nan
        return pd.concat([d, sub[d.columns]], ignore_index=True)
    return _inj(v2, "2021-11-16", "2024-12-31"), _inj(v3, "2025-02-13", ctx["cal_l"][-1]), _inj(ve, "2026-01-05", ctx["cal_26"][-1])


def op_l2_tox(d: pd.DataFrame, aux: dict[str, Any], include_pledge: bool = False) -> pd.DataFrame:
    bad = aux["evil_l2"] | (aux["pledge_l2"] if include_pledge else set())
    m = (d["sid"] == "s_20cm_l2_inst") & [((str(r.sig_date)[:10], str(r.code6).zfill(6)) in bad) for r in d.itertuples(index=False)]
    return d[~m].copy().reset_index(drop=True)
