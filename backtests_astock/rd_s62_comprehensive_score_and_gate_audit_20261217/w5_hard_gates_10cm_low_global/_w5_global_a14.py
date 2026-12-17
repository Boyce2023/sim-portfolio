#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w5_global_a14.py — Global A1..A4 and A4 30d200% <= 12/15/18/22/delete sensitivity audit."""
from __future__ import annotations

import os, pickle, sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
QUAR = Path("/Users/huaichuaibeimeng/buwen-data/_quarantine/20261214/backtest_caches/backtests_astock")
OUT_DIR = SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w5_hard_gates_10cm_low_global"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _w5_common as w5c  # noqa: E402
import _w5_s61 as s61  # noqa: E402


def eval_a14_mother_pools() -> pd.DataFrame:
    """Audit A1..A4 and A4 12/15/18/22/delete on full 33,875-row mother_pools_with_abn."""
    mp = pq.read_table(SIM / "backtests_astock/rd_abnormal_timeline_all11_20261209/mother_pools_with_abn.parquet").to_pandas()
    mp["dt"] = mp["buy_date"].astype(str).str[:10]
    mp["r80"] = mp["ret_2d_80"].astype(float)
    mp["pool_grp"] = np.where(mp["pool_10cm_2b"], "10cm_2b", np.where(mp["pool_20cm_zt"], "20cm_zt", "20cm_hot"))

    a1 = mp["zdjk_valid"].astype(bool)
    a2 = mp["reg_letter_10d"].fillna(0).to_numpy() > 0
    a3 = mp["space_10d100_t1"].fillna(100.0).to_numpy() <= 0.0
    s30 = mp["space_30d200_t1"].fillna(200.0).to_numpy()

    conds = [
        ("A1_zdjk", a1),
        ("A2_reg_letter_10d", a2),
        ("A3_sp10_le0", a3),
        ("A4_sp30_le12", s30 <= 12.0),
        ("A4_sp30_le15", s30 <= 15.0),
        ("A4_sp30_le18_BASE", s30 <= 18.0),
        ("A4_sp30_le22", s30 <= 22.0),
        ("A4_sp30_12_15_band", (s30 > 12.0) & (s30 <= 15.0)),
        ("A4_sp30_15_18_band", (s30 > 15.0) & (s30 <= 18.0)),
        ("A4_sp30_18_22_band", (s30 > 18.0) & (s30 <= 22.0)),
        ("A1_A4_le18_ALL", a1 | a2 | a3 | (s30 <= 18.0)),
        ("A1_A3_only_noA4", a1 | a2 | a3),
        ("SAFE_pool_after_A18", ~(a1 | a2 | a3 | (s30 <= 18.0))),
    ]

    rows = []
    for pg in ["ALL_MOTHER", "10cm_2b", "20cm_zt", "20cm_hot"]:
        sub_p = mp if pg == "ALL_MOTHER" else mp[mp["pool_grp"] == pg]
        for cname, mask in conds:
            m_sub = mask if pg == "ALL_MOTHER" else mask[mp["pool_grp"].to_numpy() == pg]
            hit = sub_p.loc[m_sub]
            for wn, lo, hi in w5c.WINDOWS_5Y:
                w = hit[(hit["dt"] >= lo) & (hit["dt"] <= hi)]
                st = w5c.summarize_trades(w["r80"].to_numpy(float) if not w.empty else np.array([]))
                rows.append({"source": f"MOTHER_{pg}", "condition": cname, "window": wn, **st})
    return pd.DataFrame(rows)


def eval_a14_strategies_and_s61(ctx: dict[str, Any]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Audit A1..A4 <= 18% and A4 thresholds across strategy pools + S6.1 (P0 & F_Joint)."""
    prev_all = ctx["prev_all"]
    abn = pq.read_table(SIM / "backtests_astock/rd_abn10d_oneboard_veto_20261215/sfc_abn_spaces_2021_2026.parquet").to_pandas()
    abn["date"] = abn["date"].astype(str).str[:10]; abn["code6"] = abn["code6"].astype(str).str.zfill(6)
    abn_map = {(r.date, r.code6): (float(r.sp10), float(r.sp30)) for r in abn.itertuples(index=False)}

    p12 = pickle.load(open(QUAR / "rd_factor_decay_2026h2_20261214/ten_cm/_cache/pool_1to2.pkl", "rb"))["df_h"]
    p23 = pickle.load(open(SIM / "backtests_astock/rd_factor_decay_2026h2_20261214/ten_cm/_cache/pool_2to3.pkl", "rb"))["df_h"]
    p34 = pickle.load(open(SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation/_cache/w2a_3to4_data.pkl", "rb"))["df_all"]
    p45 = pickle.load(open(SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation/_cache/w2a_4to5_data.pkl", "rb"))["df_all"]
    psh = pickle.load(open(SIM / "backtests_astock/rd_factor_decay_2026h2_20261214/ten_cm/_cache/pool_shigh.pkl", "rb"))["df_all"]
    w2b = pickle.load(open(QUAR / "rd_s44_marathon_20261209/wave2b_20cm_ablation_merge/_cache_w2b.pkl", "rb"))

    # Collect pre-A14 passing candidates per strategy
    pools = []
    # 1to2 (use m_h from pool_1to2)
    p12_f = pickle.load(open(QUAR / "rd_factor_decay_2026h2_20261214/ten_cm/_cache/pool_1to2.pkl", "rb"))
    m12 = p12_f["m_h"]
    h12 = p12.loc[m12, ["d2_dt", "dt_str", "c6", "w1_veto_a18"]].copy()
    h12["ret"] = [float((p12_f["h_cache"].get((r.d2_dt, r.c6, False)) or p12_f["h_cache"].get((r.d2_dt, r.c6, True)) or {}).get("net_ret_080", np.nan)) for r in h12.itertuples(index=False)]
    h12 = h12.dropna(subset=["ret"]).rename(columns={"d2_dt": "dt", "dt_str": "sd"})
    h12["strat"] = "s_1to2"
    pools.append(h12[["strat", "dt", "sd", "c6", "ret", "w1_veto_a18"]])

    # 2to3
    sc23 = p23["base_sc"].to_numpy(float) + p23[pickle.load(open(SIM / "backtests_astock/rd_factor_decay_2026h2_20261214/ten_cm/_cache/pool_2to3.pkl", "rb"))["atom_cols"]].sum(axis=1).to_numpy(float)
    h23 = p23.loc[(sc23 >= 120.0) & (p23["plate_sz"] < 15) & p23["net_ret_080"].notna(), ["dt", "sig_date", "c6", "net_ret_080", "w1_veto_a18"]].rename(columns={"sig_date": "sd", "net_ret_080": "ret"})
    h23["strat"] = "s_2to3"
    pools.append(h23[["strat", "dt", "sd", "c6", "ret", "w1_veto_a18"]])

    # shigh & 20cm L4/L2/L1
    hsh = psh.loc[(psh["score_v231"] >= 65.0) & psh["net_ret_080"].notna(), ["buy_date", "d1", "code", "net_ret_080", "w1_veto_a18"]].rename(columns={"buy_date": "dt", "d1": "sd", "code": "c6", "net_ret_080": "ret"})
    hsh["strat"] = "s_high"
    pools.append(hsh[["strat", "dt", "sd", "c6", "ret", "w1_veto_a18"]])
    for sname, key, scc, thr in [("s_20cm_l4", "l4", "new_score_uni", 70.0), ("s_20cm_l2", "l2", "new_score_uni_full", 70.0), ("s_20cm_l1", "l1", "new_score_uni", 70.0)]:
        d = w2b[key]
        sub = d.loc[(d[scc] >= thr) & d["ret_use"].notna(), ["dt", "sig_date", "c6", "ret_use", "space_10d100_t1", "space_30d200_t1", "reg_letter_10d", "zdjk_active"]].copy()
        sub["sd"] = sub["sig_date"].astype(str).str[:10]
        sub["w1_veto_a18"] = sub["zdjk_active"].fillna(False).astype(bool) | (sub["reg_letter_10d"].fillna(0) > 0) | (sub["space_10d100_t1"].fillna(100) <= 0) | (sub["space_30d200_t1"].fillna(200) <= 18.0)
        sub["strat"] = sname
        pools.append(sub.rename(columns={"ret_use": "ret"})[["strat", "dt", "sd", "c6", "ret", "w1_veto_a18"]])

    all_p = pd.concat(pools, ignore_index=True)
    all_p["dt"] = all_p["dt"].astype(str).str[:10]; all_p["c6"] = all_p["c6"].astype(str).str.zfill(6)
    all_p["sd"] = [str(r.sd)[:10] if (pd.notna(r.sd) and str(r.sd)[:4].isdigit()) else prev_all.get(r.dt, "") for r in all_p.itertuples(index=False)]
    all_p["sp10"] = [abn_map.get((r.sd, r.c6), (100.0, 200.0))[0] for r in all_p.itertuples(index=False)]
    all_p["sp30"] = [abn_map.get((r.sd, r.c6), (100.0, 200.0))[1] for r in all_p.itertuples(index=False)]

    st_rows = []
    for sname in sorted(all_p["strat"].unique()) + ["ALL_STRATS"]:
        sub = all_p if sname == "ALL_STRATS" else all_p[all_p["strat"] == sname]
        for lbl, m in [
            ("VETO_A14_le18", sub["w1_veto_a18"].astype(bool)),
            ("BAND_sp30_le12", sub["sp30"] <= 12.0),
            ("BAND_sp30_12_18", (sub["sp30"] > 12.0) & (sub["sp30"] <= 18.0)),
            ("BAND_sp30_18_22", (sub["sp30"] > 18.0) & (sub["sp30"] <= 22.0)),
            ("BAND_sp30_22_25", (sub["sp30"] > 22.0) & (sub["sp30"] <= 25.0)),
        ]:
            hit = sub[m]
            for wn, lo, hi in w5c.WINDOWS_5Y:
                w = hit[(hit["dt"] >= lo) & (hit["dt"] <= hi)]
                st = w5c.summarize_trades(w["ret"].to_numpy(float) if not w.empty else np.array([]))
                st_rows.append({"source": sname, "condition": lbl, "window": wn, **st})

    # S6.1 tightening sensitivity (<=22, <=25, <=30) and relaxing (off on 1to2+2to3)
    s61_rows = []
    for bk in ("P0", "F_Joint"):
        v2b = ctx["v2_p0"] if bk == "P0" else ctx["v2_fj"]
        v3b = ctx["v3_p0"] if bk == "P0" else ctx["v3_fj"]
        veb = ctx["ve_p0"] if bk == "P0" else ctx["ve_fj"]
        rb, _ = s61.eval_s61_one(ctx, "A4_BASE_le18", bk, v2b, v3b, veb)
        bmap = {r["window"]: (r["nav_120x"], r["casc_120x"]) for r in rb}
        for r in rb:
            s61_rows.append({**r, "group": "a14", "d_nav_120x": 1.0, "d_casc_120x": 1.0, "drop_n": 0, "add_n": 0, "dropped": "", "added": ""})
        for thr in (22.0, 25.0, 30.0):
            f2 = v2b[v2b["space_30d200_t1"].fillna(200.0) > thr].copy()
            f3 = v3b[v3b["space_30d200_t1"].fillna(200.0) > thr].copy()
            fe = veb[veb["space_30d200_t1"].fillna(200.0) > thr].copy()
            rn, tn = s61.eval_s61_one(ctx, f"A4_TIGHTEN_le{int(thr)}", bk, f2, f3, fe)
            tmap = {x["epoch"]: x for x in tn}
            for r in rn:
                bn, bc = bmap[r["window"]]
                ep = "M2" if r["window"] == "M2_IS" else ("Ext26" if r["window"] == "Ext26" else "M3")
                tr = tmap.get(ep, {})
                s61_rows.append({**r, "group": "a14", "d_nav_120x": round(r["nav_120x"] / bn, 4), "d_casc_120x": round(r["casc_120x"] / bc, 4),
                                 "drop_n": tr.get("drop_n", 0), "add_n": tr.get("add_n", 0), "dropped": tr.get("dropped", ""), "added": tr.get("added", "")})
    return pd.DataFrame(st_rows), s61_rows
