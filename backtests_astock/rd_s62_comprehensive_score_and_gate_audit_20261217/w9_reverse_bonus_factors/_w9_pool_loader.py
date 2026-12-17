#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w9_pool_loader.py — Normalize full 5Y candidate pools (passed + near-threshold + gate-blocked) across all strategies."""
from __future__ import annotations

import json
import pickle
import sys
from typing import Any

import numpy as np
import pandas as pd

from _w9_common import DECAY_CACHE, RAW_1TO2_PKL, SIM, W4_DIR, W7_DIR, W8_DIR, ret30_to_80, ret80_to_120

if str(SIM / "scripts") not in sys.path:
    sys.path.insert(0, str(SIM / "scripts"))
if str(W8_DIR) not in sys.path:
    sys.path.insert(0, str(W8_DIR))

from _w8_common import apply_l4_s5_e02  # noqa: E402


def _mtm30_to_80_json(pairs_raw: Any, r30: float, r80: float) -> str:
    if pairs_raw is None or (isinstance(pairs_raw, float) and np.isnan(pairs_raw)):
        return "[]"
    ps = json.loads(pairs_raw) if isinstance(pairs_raw, str) else list(pairs_raw)
    if not ps:
        return "[]"
    rat = (1.0 + float(r80)) / max(1e-8, 1.0 + float(r30))
    out = [[str(d)[:10], float(m)] for d, m in ps]
    out[-1][1] = float(out[-1][1]) * rat
    return json.dumps(out)


def _to_int(v: Any, default: int) -> int:
    try:
        fv = float(v)
        return int(fv) if np.isfinite(fv) else default
    except Exception:
        return default


def _base_rec(
    sid: str, bd: str, sd: str, ed: str, bh: Any, eh: Any, c6: str, nm: str,
    sc: float, thr: float, gates_ok: bool, r80: float, mtm80: str,
    untrig: bool = False, tie_bps: float = 0.0, prio_tie: float = 0.0,
    open_pct: float = 0.0, exit_at_open: bool = False, gate_tag: str = "", extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    r80_f = float(r80) if np.isfinite(r80) else np.nan
    r120_f = float(ret80_to_120(r80_f)) if np.isfinite(r80_f) else np.nan
    d = {
        "sid": sid, "buy_date": str(bd)[:10], "sig_date": str(sd)[:10], "exit_date": str(ed)[:10],
        "buy_hhmm": _to_int(bh, 925), "exit_hhmm": _to_int(eh, 1500), "code6": str(c6).zfill(6), "name": str(nm),
        "score": float(sc), "thr": float(thr), "margin": float(sc - thr),
        "gates_active": bool(gates_ok), "gate_tag": str(gate_tag),
        "net_ret_080": r80_f, "net_ret_120": r120_f, "mtm_pairs_json": mtm80,
        "is_untrig": bool(untrig), "tie_amt_bps": float(tie_bps), "prio_tie": float(prio_tie),
        "open_pct": float(open_pct), "exit_at_open": bool(exit_at_open),
    }
    if extra:
        d.update(extra)
    return d


def load_1to2_full() -> pd.DataFrame:
    r12 = pd.read_pickle(RAW_1TO2_PKL)
    rows = []
    for r in r12.itertuples(index=False):
        sc = float(r.s45_score)
        thr = float(r.thr_vec)
        sp_ok = float(r.sp_score) >= 45.0
        r30 = float(r.net_ret_030)
        r80 = float(r.net_ret_080)
        rows.append(_base_rec(
            "s_1to2", r.dt, r.sig_date, r.exit_dt, int(r.buy_hhmm or 925), int(r.exit_hhmm or 1500),
            r.c6, r.name, sc, thr, sp_ok, r80, _mtm30_to_80_json(r.mtm_pairs_030, r30, r80),
            exit_at_open=bool(getattr(r, "exit_at_open", False)),
            open_pct=float(getattr(r, "open_pct", 0.0) or 0.0),
            gate_tag="" if sp_ok else "SP_LT_45",
            extra={"sp_score": float(r.sp_score), "sv_off": float(getattr(r, "sv_off", 0.0) or 0.0),
                   "f_auc_plate_yz": float(getattr(r, "f_auc_plate_yz", 0.0) or 0.0)},
        ))
    return pd.DataFrame(rows)


def load_2to3_full() -> pd.DataFrame:
    p23 = pickle.load(open(DECAY_CACHE / "pool_2to3.pkl", "rb"))
    rows = []
    for is_tf, df_x in [(False, p23["df_h"]), (True, p23["df_tf"])]:
        for r in df_x.itertuples(index=False):
            if not np.isfinite(r.net_ret_080):
                continue
            op = float(r.open_pct)
            psz = int(r.plate_sz)
            a18 = bool(r.w1_veto_a18)
            sv60 = int(getattr(r, "sv_org_60d", 0) or 0)
            cg = bool(getattr(r, "core_gate", True)) if is_tf else True
            bd = str(r.dt)[:10]
            g_ok = (-0.065 <= op <= 0.025) and (psz < 15) and (not a18) and cg and (not (bd >= "2025-01-01" and sv60 >= 20))
            gtag = []
            if not (-0.065 <= op <= 0.025): gtag.append("OPEN")
            if psz >= 15: gtag.append("PLATE15")
            if a18: gtag.append("A18")
            if not cg: gtag.append("CORE")
            if bd >= "2025-01-01" and sv60 >= 20: gtag.append("ORG20")
            r30, r80 = float(r.net_ret_030), float(r.net_ret_080)
            rows.append(_base_rec(
                "s_2to3", bd, r.sig_date, r.exit_dt, int(r.buy_hhmm or 925), int(r.exit_hhmm or 1500),
                r.c6, r.name, float(r.base_sc), 90.0, g_ok, r80, _mtm30_to_80_json(r.mtm_pairs_030, r30, r80),
                open_pct=op, gate_tag="|".join(gtag),
                extra={"plate": str(getattr(r, "plate", "")), "plate_sz": psz,
                       "f_P4_3": float(getattr(r, "f_P4_3", 0.0) or 0.0),
                       "f_P3_2": float(getattr(r, "f_P3_2", 0.0) or 0.0),
                       "f_U4": float(getattr(r, "f_U4", 0.0) or 0.0),
                       "f_U5": float(getattr(r, "f_U5", 0.0) or 0.0)},
            ))
    return pd.DataFrame(rows)


def load_3to4_full() -> pd.DataFrame:
    df = pickle.load(open(W4_DIR / "_cache/w4_3to4_full_pool.pkl", "rb"))
    rows = []
    for r in df.itertuples(index=False):
        if not np.isfinite(r.net_ret_080):
            continue
        gf = str(getattr(r, "gate_fail", "") or "")
        a18 = bool(getattr(r, "a1_a4_veto", False))
        g_ok = bool(r.can_buy) and bool(r.bmask) and (gf == "PASS_SKEL") and (not a18)
        r30, r80 = float(r.net_ret_030), float(r.net_ret_080)
        rows.append(_base_rec(
            "s_3to4", r.dt, r.sig_date, r.exit_dt, int(r.buy_hhmm or 925), int(r.exit_hhmm or 1500),
            r.c6, r.name, float(r.sc_s45), 90.0, g_ok, r80, _mtm30_to_80_json(r.mtm_pairs_030, r30, r80),
            prio_tie=float(getattr(r, "prio_tie", 0.0) or 0.0),
            open_pct=float(getattr(r, "open_pct", 0.0) or 0.0),
            exit_at_open=bool(getattr(r, "exit_at_open", False)),
            gate_tag="" if g_ok else (gf + ("|A18" if a18 else "")),
            extra={"f_U02_xq4": float(getattr(r, "f_U02_xq4", 0.0) or 0.0),
                   "has_tox_e34": bool(getattr(r, "has_tox_e34", False)),
                   "tox_impair_forecast": bool(getattr(r, "tox_impair_forecast", False)),
                   "tox_true_evil": bool(getattr(r, "tox_true_evil", False)),
                   "a4_sp30_18": bool(getattr(r, "a4_sp30_18", False)),
                   "a1_a4_veto": a18,
                   "can_buy_bmask": bool(r.can_buy) and bool(r.bmask)},
        ))
    return pd.DataFrame(rows)


def load_4to5_full() -> pd.DataFrame:
    df = pickle.load(open(W4_DIR / "_cache/w4_4to5_full_pool.pkl", "rb"))
    rows = []
    for r in df.itertuples(index=False):
        if not np.isfinite(r.net_ret_080):
            continue
        a18 = bool(getattr(r, "a1_a4_veto", False))
        ib = bool(getattr(r, "in_base_pool", False))
        g_ok = bool(r.can_buy) and ib and (not a18)
        r30, r80 = float(r.net_ret_030), float(r.net_ret_080)
        gtag = []
        if not ib:
            if not bool(getattr(r, "core_gate", False)): gtag.append("CORE")
            if bool(getattr(r, "d4_blown_pm", False)): gtag.append("BLOWN_PM")
            if bool(getattr(r, "has_tox_master", False)): gtag.append("TOX")
            if float(getattr(r, "hr_pit", 1.0) or 0.0) < 0.12: gtag.append("HR12")
        if a18: gtag.append("A18")
        rows.append(_base_rec(
            "s_4to5", r.dt, r.sig_date, r.exit_dt, int(r.buy_hhmm or 925), int(r.exit_hhmm or 1500),
            r.c6, r.name, float(r.sc_s45), 114.0, g_ok, r80, _mtm30_to_80_json(r.mtm_pairs_030, r30, r80),
            open_pct=float(getattr(r, "open_pct", 0.0) or 0.0),
            exit_at_open=bool(getattr(r, "exit_at_open", False)),
            gate_tag="" if g_ok else "|".join(gtag),
            extra={"f45_lhb_quant_sell_s45": float(getattr(r, "f45_lhb_quant_sell_s45", 0.0) or 0.0),
                   "f45_env_dow_thufri": float(getattr(r, "f45_env_dow_thufri", 0.0) or 0.0),
                   "has_tox_master": bool(getattr(r, "has_tox_master", False)),
                   "tox_impair_forecast": bool(getattr(r, "tox_impair_forecast", False)),
                   "tox_true_evil": bool(getattr(r, "tox_true_evil", False)),
                   "hr_pit": float(getattr(r, "hr_pit", 1.0) or 0.0),
                   "core_gate": bool(getattr(r, "core_gate", False)),
                   "d4_blown_pm": bool(getattr(r, "d4_blown_pm", False)),
                   "a1_a4_veto": a18, "can_buy": bool(r.can_buy)},
        ))
    return pd.DataFrame(rows)


def load_shigh_full() -> pd.DataFrame:
    df = pickle.load(open(W4_DIR / "_cache/w4_shigh_full_pool.pkl", "rb"))
    rows = []
    for r in df.itertuples(index=False):
        op2 = float(r.op2)
        veto = (
            (not bool(r.sim_ok)) or (op2 > 0.045) or (op2 < -0.065)
            or bool(r.s_reg) or bool(r.tox) or (float(r.ex_reg5 or 0.0) >= 2)
            or (float(r.lh1 or 0.0) >= 3) or bool(r.us_drop_veto) or bool(r.early_launch_veto)
            or (float(r.d1_to or 0.0) > 35.0) or bool(r.a1_a4_veto)
        )
        sc_pre = float(r.base_v51) - float(r.f_qu1) - float(r.f_kpl_theme) - float(r.f_top_locked)
        sc = sc_pre + (6.0 if (sc_pre >= 88.0 and bool(getattr(r, "in_pion_sweet", False))) else 0.0)
        un = bool(getattr(r, "is_untrig", False))
        r30 = 0.0 if un else float(r.net_ret_030)
        r80 = 0.0 if un else float(r.net_ret_080)
        mtm80 = "[]" if un else _mtm30_to_80_json(r.mtm_030, r30, r80)
        rows.append(_base_rec(
            "s_high", r.buy_date, r.sig_date, r.exit_date, r.buy_hhmm, r.exit_hhmm,
            r.code6, r.name, sc, 88.0, (not veto), r80, mtm80, untrig=un,
            tie_bps=float(getattr(r, "tie_amt_bps", 0.0) or 0.0), open_pct=op2,
            gate_tag="" if not veto else "SH_VETO",
            extra={"sc_pre_sweet": sc_pre, "in_pion_sweet": bool(getattr(r, "in_pion_sweet", False)),
                   "a1_a4_veto": bool(r.a1_a4_veto), "d1_to": float(r.d1_to or 0.0),
                   "lh1": float(r.lh1 or 0.0), "tox": bool(r.tox), "s_reg": bool(r.s_reg),
                   "a4_sp30_18": bool(getattr(r, "a4_sp30_18", False)),
                   "tox_impair_forecast": bool(getattr(r, "tox_impair_forecast", False)),
                   "tox_true_evil": bool(getattr(r, "tox_true_evil", False))},
        ))
    return pd.DataFrame(rows)


def load_20cm_full() -> pd.DataFrame:
    rows = []
    # L4
    df4 = pd.read_parquet(W8_DIR / "_cache/l4_5y_pool.parquet")
    df4_e02 = apply_l4_s5_e02(df4.assign(score_orig=df4["score"]), apply_e02=True)
    # Note: apply_l4_s5_e02 filters out <70 rows; for full near-threshold pool we compute score after e02 directly on all rows
    sc4_all = df4["score"].to_numpy(float) + np.where(df4["w15_s5"].fillna(False).to_numpy(bool), df4["delta_e02_s5"].fillna(0.0).to_numpy(float), 0.0)
    for i, r in enumerate(df4.itertuples(index=False)):
        g_ok = bool(r.gates_active)
        gtag = []
        if not bool(r.gate_a1_a4): gtag.append("A1_A4")
        if not bool(r.margin_elig): gtag.append("NO_MARGIN_F061")
        if float(r.sw2_max_stk or 0.0) >= 4.0: gtag.append("SW2_4")
        if int(r.mkt_ice_3d_max or 0) >= 3: gtag.append("ICE3")
        if bool(r.is_ov_veto): gtag.append("OV")
        if bool(r.b2_veto): gtag.append("B2")
        rows.append(_base_rec(
            "s_20cm_l4_v11", r.buy_date, r.sig_date, r.exit_date, 925, int(r.exit_hhmm or 1500),
            r.code6, r.name, float(sc4_all[i]), 70.0, g_ok, float(r.net_ret), str(r.mtm_pairs_json),
            tie_bps=float(r.tie_amt_bps or 0.0), open_pct=float(r.open_ret or 0.0), gate_tag="|".join(gtag),
            extra={"margin_elig": bool(r.margin_elig), "gate_a1_a4": bool(r.gate_a1_a4),
                   "b1_pen": float(r.b1_pen or 0.0), "f_yz20_s45": float(r.f_yz20_s45 or 0.0),
                   "sw2_max_stk": float(r.sw2_max_stk or 0.0), "mkt_ice_3d_max": int(r.mkt_ice_3d_max or 0),
                   "is_ov_veto": bool(r.is_ov_veto), "b2_veto": bool(r.b2_veto), "score_pre_e02": float(r.score)},
        ))
    # L2
    df2 = pd.read_parquet(W8_DIR / "_cache/l2_5y_pool.parquet")
    for r in df2.itertuples(index=False):
        g_ok = bool(r.gates_active)
        gtag = []
        if not bool(r.gate_a1_a4): gtag.append("A1_A4")
        if float(r.fund_same_chg or 0.0) >= 8.0: gtag.append("C2_FUND8")
        rows.append(_base_rec(
            "s_20cm_l2_inst", r.buy_date, r.sig_date, r.exit_date, 925, int(r.exit_hhmm or 1500),
            r.code6, r.name, float(r.score), 70.0, g_ok, float(r.net_ret), str(r.mtm_pairs_json),
            tie_bps=float(r.tie_amt_bps or 0.0), open_pct=float(r.open_ret or 0.0), gate_tag="|".join(gtag),
            extra={"gate_a1_a4": bool(r.gate_a1_a4), "fund_same_chg": float(r.fund_same_chg or 0.0),
                   "l2_tiebreak_bonus": float(r.l2_tiebreak_bonus or 0.0),
                   "sc_b_air": float(r.sc_b_air or 0.0), "d_quad1": float(r.d_quad1 or 0.0),
                   "score_pre_c2": float(r.score_pre_c2), "l2_c2_yield_elig": bool(r.l2_c2_yield_elig)},
        ))
    # L1
    df1 = pd.read_parquet(W8_DIR / "_cache/l1_5y_pool.parquet")
    for r in df1.itertuples(index=False):
        g_ok = bool(r.gates_active)
        gtag = []
        if not bool(r.gate_a1_a4): gtag.append("A1_A4")
        if float(r.sw2_max_stk or 0.0) >= 4.0: gtag.append("SW2_4")
        if bool(r.is_ov_veto): gtag.append("OV")
        rows.append(_base_rec(
            "s_20cm_l1_lowopen", r.buy_date, r.sig_date, r.exit_date, 925, int(r.exit_hhmm or 1500),
            r.code6, r.name, float(r.score), 70.0, g_ok, float(r.net_ret), str(r.mtm_pairs_json),
            tie_bps=float(r.tie_amt_bps or 0.0), open_pct=float(r.open_ret or 0.0), gate_tag="|".join(gtag),
            extra={"gate_a1_a4": bool(r.gate_a1_a4), "d_p1": float(r.d_p1 or 0.0),
                   "d_p2_siph": float(r.d_p2_siph or 0.0), "k_mon_pts": float(r.k_mon_pts or 0.0),
                   "sw2_max_stk": float(r.sw2_max_stk or 0.0), "is_ov_veto": bool(r.is_ov_veto)},
        ))
    return pd.DataFrame(rows)
