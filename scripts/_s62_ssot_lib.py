#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_s62_ssot_lib.py — Clean S6.2 5Y SSOT pool & simulator helpers (true 13+1 live parity)."""
from __future__ import annotations
import json, pickle, sys
from pathlib import Path
from typing import Any, Callable
import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
W6 = SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w6_s62_joint_qa"
KD_DIR = SIM / "backtests_astock/rd_duli_kayidong_transient_20261215"
for _p in (W6, KD_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _w6_common import RD_S62, apply_oh3, load_base_ctx, p3  # noqa: E402
from _w6_tr_core import load_aux_packs  # noqa: E402
from _w6_tr_ops import op_3to4_zombies, op_5ban_yizi_le2, op_l4_tox_clean, op_s1c_5y  # noqa: E402
from _w6_tr_ops2 import load_w2_astock2_helper  # noqa: E402

CN_NAME = {
    "s_5ban": "独立五板", "s_duli_kayidong": "独立卡异动",
    "s_3to4": "三进四", "s_high": "高标首阴", "s_2to3": "二进三",
    "s_4to5": "四进五", "s_1to2": "一进二", "s_fangong": "反攻",
    "s_20cm_l4_v11": "20cm深水V1.1", "s_20cm_l2_inst": "20cm早盘真公募",
    "s_20cm_l1_lowopen": "20cm早盘低开", "Abn_1s": "控异动低吸",
    "S4_Pure": "控异动S4", "C3_A14": "控异动C3", "Duli4b": "独立四板",
    "s_a2_tech_top2_yield": "astock2科技Top2让位",
}

def resolve_cn_strategy(row: dict[str, Any]) -> str:
    sid = str(row.get("sid", ""))
    st = str(row.get("strategy", ""))
    if sid == "tier2_fill":
        if st in CN_NAME:
            return CN_NAME[st]
        return f"控异动({st})" if "abn" in st.lower() else (st or "第2层让路")
    return CN_NAME.get(sid, CN_NAME.get(st, sid))

def build_kayidong_tier1(prev_all: dict, ice_3d_max: dict) -> pd.DataFrame:
    import _lib_transient as lt, _lib_prewave as lp, _lib_sim as ls
    from step1_2026_sensitivity_and_trades import _build_trades_2026
    s6 = pickle.load(open(p3.S6_CACHE, "rb"))
    bms, _, _, _ = lp.load_indices()
    cal_full = s6["cal_full"]
    imaps = {k: np.array([float(bms[k].get(d, 0.0)) for d in cal_full], dtype=np.float64) for k in ("60", "00")}
    pool = pd.read_parquet(lt.PREV_PW / "_cache/prewave_mother_pool.parquet")
    p26 = pool[pool["t1_date"] >= "2026-10-01"].copy().reset_index(drop=True)
    oh = pd.read_parquet(lt.PREV_PW / "_cache/prewave_cand_ohlc.parquet")
    stk_pw = ls.build_stk_dict(oh[oh["date"] >= "2026-09-01"].copy().reset_index(drop=True), cal_full)
    m = (p26["a14_t_ok"] & (p26["sp10_t"] > 0.0) & (p26["wave_class"] == "PreWave_1_8d")
         & (p26["mkt_t"] >= 1.3) & (p26["mkt_t"] < 2.2) & p26["streak"].between(3, 5) & (p26["sp10_t"] <= 12.0))
    tr = _build_trades_2026(p26, stk_pw, imaps, False, {"hold_cap": 2, "zt_ride": False, "abn_dev": 0.95, "weak_open_cut": -0.05}, m)
    rows = []
    for r in tr.to_dict("records"):
        bd = str(r["buy_date"])[:10]
        sd = str(r["orig_sig_date"])[:10]
        rows.append({
            "buy_date": bd, "sig_date": sd, "t0_date": sd, "buy_hhmm": int(r["buy_hhmm"]),
            "exit_date": str(r["exit_date"])[:10], "exit_hhmm": int(r["exit_hhmm"]),
            "code6": str(r["code6"]).zfill(6), "name": str(r["name"]),
            "sid": "s_duli_kayidong", "strategy": "s_duli_kayidong", "tier": "s_duli_kayidong",
            "score": float(r.get("t_amt_yi", 0.0)), "gross_ret": float(r["gross_ret"]),
            "net_ret": float(r["net_ret_080"]), "is_untrig": False,
            "mtm_pairs_json": str(r["mtm_pairs_json"]), "tie_amt_bps": float(r.get("t_amt_yi", 0.0)),
            "is_wide": False, "mkt_ice_3d_max": int(ice_3d_max.get(sd, 0)),
        })
    return pd.DataFrame(rows)

def make_s62_rank_fn(use_cprot: bool = True) -> Callable:
    prio = {**p3.S45_PRIO, "s_duli_kayidong": 0.2}
    def _fn(r: dict[str, Any], dt: str = "", m: Any = None) -> tuple:
        sid = str(r["sid"])
        bh, sc = int(r["buy_hhmm"]), float(r["score"])
        tier, tie = str(r.get("tier", sid)), -float(r.get("tie_amt_bps", 0.0) or 0.0)
        pv = float(prio[sid])
        is_w = 1 if bool(r.get("is_wide", False)) else 0
        grp = 0.0 if pv < 10.0 else pv
        if sid in p3.RANGLU_SIDS:
            mid, ph = float(p3.S45_SUB[sid]), 0
        elif sid in ("s_4to5", "s_fangong"):
            mid, ph = pv, 0
        else:
            mid = pv
            ph = 0 if (bh == 925 or tier in p3.T1_S_TIERS) else 1
        if use_cprot:
            ldr = 0 if pv < 1.0 else 1
            res = 1 if bool(r.get("ai_top2", False)) else 0
            return (is_w, grp, ldr, ph, -res, mid, -sc, bh, tie)
        return (is_w, grp, ph, mid, -sc, bh, tie)
    return _fn

def build_a2_yield_t2(w2h: dict, v3_s62: pd.DataFrame, prev_all: dict, mkt_amt_t: dict, ice_3d_max: dict, lo: str, hi: str) -> pd.DataFrame:
    from _w2_common import STRAT_SCALE
    sub = w2h["pool_2y"]
    sub = sub[(sub["buy_date"] >= lo) & (sub["buy_date"] <= hi)].copy()
    scales = sub["sid"].map(STRAT_SCALE).fillna(100.0).to_numpy(float) / 100.0
    bonus = np.where(sub["ai_top2_tech"].fillna(False).to_numpy(bool), 8.0 * scales, 0.0)
    sc0, thr = sub["score_fjoint"].to_numpy(float), sub["thr"].to_numpy(float)
    pm = (sc0 < thr) & (sc0 + bonus >= thr) & (~sub["is_untrig"].astype(bool).to_numpy())
    if not pm.any():
        return pd.DataFrame()
    exist = set(zip(v3_s62["buy_date"].astype(str).str[:10], v3_s62["code6"].astype(str).str.zfill(6)))
    cand = sub.loc[pm].copy()
    cand["score"] = (sc0 + bonus)[pm]
    cand["gross_ret"] = (1.0 + cand["net_ret_080"].astype(float)) / 0.992 - 1.0
    cand = cand[~cand.apply(lambda r: (str(r["buy_date"])[:10], str(r["code6"]).zfill(6)) in exist, axis=1)]
    if cand.empty:
        return pd.DataFrame()
    return p3.prepare_tier2_candidates(cand, "s_a2_tech_top2_yield", prev_all, mkt_amt_t, ice_3d_max, min_amt_t=0.0, sub_prio=2.0)
