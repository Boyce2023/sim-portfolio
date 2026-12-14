#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_mine_registry_extra.py — Mine F004..F039 Gate 1 & F040..F076 (F061/F066/F069/F075) era-divergent clues."""
from __future__ import annotations

import glob
from pathlib import Path
from typing import Any

import pandas as pd

from _miner_common import SIM, is_fin_forbidden


def mine_f004_f039_gate1(reg: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    clues: list[dict[str, Any]] = []
    for fdir in sorted(glob.glob(str(SIM / "backtests_astock/rd_tgb30_grand_distill_20261210/*/F0*"))):
        fid = Path(fdir).name
        meta = reg.get(fid, {})
        if is_fin_forbidden(meta.get("name", "")) or is_fin_forbidden(meta.get("summary", "")):
            continue
        p1 = Path(fdir) / "gate1_fullmarket.csv"
        if not p1.exists():
            continue
        df = pd.read_csv(p1)
        for (grp, bkt), g in df.groupby(["grp", "bucket"]):
            if str(bkt) == "BASE":
                continue
            ep = {r["epoch"]: r for _, r in g.iterrows()}
            if "21-24" not in ep or "25-26" not in ep:
                continue
            s21, s256 = ep["21-24"].get("dew_spread_pp"), ep["25-26"].get("dew_spread_pp")
            n256 = int(ep["25-26"].get("n_raw", 0) or 0)
            if pd.isna(s21) or pd.isna(s256) or n256 < 20:
                continue
            if (s21 <= 0.3 and s256 >= 1.2) or (s21 >= -0.3 and s256 <= -1.2) or abs(s256 - s21) >= 2.8:
                clues.append({
                    "source": "REGISTRY_G1", "fid": fid, "factor": f"{meta.get('name', fid)} | {bkt}",
                    "strategy": str(grp), "variant": "GATE1_BUCKET", "verdict": meta.get("verdict", ""),
                    "sp21_24": round(float(s21), 2), "sp25_26": round(float(s256), 2), "n256": n256,
                    "dead_reason": meta.get("summary", ""), "score": abs(float(s256)),
                })
    return clues


def mine_f040_f076(reg: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    clues: list[dict[str, Any]] = []
    # 1. line23 atomic stage1 + stage2 (F061/F062 pool)
    s1p = SIM / "backtests_astock/rd_tgb_top10_3lines_20261211/line23_atomic_inject_replace/stage1_factor_leg_matrix.csv"
    if s1p.exists():
        df1 = pd.read_csv(s1p)
        for _, r in df1.iterrows():
            fac = str(r["factor"])
            if is_fin_forbidden(fac):
                continue
            s21, s25, s26 = r["spread_2124_pp"], r["spread_25_pp"], r["spread_oos_pp"]
            if pd.notna(s21) and pd.notna(s25) and pd.notna(s26):
                if (s21 <= 0.5 and s25 >= 2.0 and s26 >= 2.0) or (s21 >= -0.5 and s25 <= -2.0 and s26 <= -2.0):
                    clues.append({
                        "source": "F061_ATOMIC_S1", "fid": "F061_POOL", "factor": fac,
                        "strategy": f"{r['layer']}:{r['leg']}", "variant": "SPREAD", "verdict": "UNINJECTED_POOL",
                        "sp21_24": round(float(s21), 2), "sp25": round(float(s25), 2), "sp26": round(float(s26), 2),
                        "n_fin": int(r["n_fin"]), "dead_reason": "Pool scan for F061", "score": abs(float(s25)) + abs(float(s26)),
                    })
    s2p = SIM / "backtests_astock/rd_tgb_top10_3lines_20261211/line23_atomic_inject_replace/stage2_line2_joint_results.csv"
    if s2p.exists():
        df2 = pd.read_csv(s2p)
        b = df2.iloc[0]
        bm2, b25, b26 = float(b["m2_80x"]), float(b["y25_80x"]), float(b["oos26_80x"])
        for _, r in df2.iloc[1:].iterrows():
            tag = str(r["tag"])
            if is_fin_forbidden(tag):
                continue
            m2, y25, y26 = float(r["m2_80x"]), float(r["y25_80x"]), float(r["oos26_80x"])
            if y25 > b25 * 1.005 and y26 > b26 * 1.005 and m2 <= bm2 * 1.02:
                clues.append({
                    "source": "F061_GATE5", "fid": "F061_S2", "factor": tag, "strategy": "ALL_S45",
                    "variant": str(r["kind"]), "verdict": "FAIL_OR_ALT",
                    "b21": round(bm2, 1), "v21": round(m2, 1), "b25": round(b25, 2), "v25": round(y25, 2),
                    "b26": round(b26, 2), "v26": round(y26, 2),
                    "dead_reason": "Killed by M2_Hist9S IS collapse" if m2 < bm2 else "Cascade or alt",
                    "score": (y25 / b25) * (y26 / b26),
                })
    # 2. Gate 5 CSVs (F069 old leader, F075 authenticity)
    for name, fid, p in [
        ("F069_GATE5", "F069", SIM / "backtests_astock/rd_old_leader_rotation_20261211/track4_refined_3dir_gate5/track4_gate5_results.csv"),
        ("F075_GATE5", "F075", SIM / "backtests_astock/rd_authenticity_5y_20261214/gate5_critic/gate5_authenticity_results.csv"),
    ]:
        if not p.exists():
            continue
        df = pd.read_csv(p)
        b = df.iloc[0]
        bm2, b25, b26 = float(b["m2_80x"]), float(b["y25_80x"]), float(b["oos26_80x"])
        for _, r in df.iloc[1:].iterrows():
            m2, y25, y26 = float(r["m2_80x"]), float(r["y25_80x"]), float(r["oos26_80x"])
            if y25 > b25 * 1.005 and y26 > b26 * 1.005 and m2 <= bm2 * 1.05:
                clues.append({
                    "source": name, "fid": fid, "factor": str(r["tag"]), "strategy": "ALL_S45_F061",
                    "variant": str(r.get("group", "")), "verdict": reg.get(fid, {}).get("verdict", ""),
                    "b21": round(bm2, 1), "v21": round(m2, 1), "b25": round(b25, 2), "v25": round(y25, 2),
                    "b26": round(b26, 2), "v26": round(y26, 2),
                    "dead_reason": reg.get(fid, {}).get("summary", "")[:160], "score": (y25 / b25) * (y26 / b26),
                })
    return clues
