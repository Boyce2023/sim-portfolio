#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_relay_gate5_lib.py — S4.5+F061 Gate 5 evaluator for cross-ladder entry/exit/joint hooks."""
from __future__ import annotations

import os, sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
LINE23 = SIM / "backtests_astock/rd_tgb_top10_3lines_20261211/line23_atomic_inject_replace"
OLD_T3 = SIM / "backtests_astock/rd_old_leader_rotation_20261211/track3_gate5_and_standalone"
for _p in (LINE23, OLD_T3):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _atomic_common import calc_120bps_daily_nav  # noqa: E402
from _atomic_joint_engine import assemble_with_hooks, init_s45_context  # noqa: E402
from run_partA_gate5 import _l4_f061_hook  # noqa: E402
from step4_anti_overfit_audit import _strict_code_luck  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _jw_common as jwc  # noqa: E402
import _jw_eval as jwe  # noqa: E402


def _dew_stats(tdf: pd.DataFrame, lo: str, hi: str) -> tuple[float, float]:
    sub = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)]
    if sub.empty:
        return 0.0, 0.0
    g = sub.groupby("buy_date")["net_ret"].mean()
    return round(float(g.mean() * 100.0), 3), round(float((g > 0).mean() * 100.0), 1)


def _fixed_slot_exit_nav(base_tdf: pd.DataFrame, base_pool: pd.DataFrame, var_pool: pd.DataFrame, lo: str, hi: str) -> dict[str, Any]:
    """Evaluate pure exit-override alpha on EXACT baseline trades with zero slot-cascade changes."""
    bp = base_pool[~base_pool["is_untrig"].fillna(False)]
    vp = var_pool[~var_pool["is_untrig"].fillna(False)]
    blu = {(str(r.sid), str(r.buy_date)[:10], str(r.code6).zfill(6)): float(r.net_ret) for r in bp.itertuples(index=False)}
    vlu = {(str(r.sid), str(r.buy_date)[:10], str(r.code6).zfill(6)): float(r.net_ret) for r in vp.itertuples(index=False)}
    sub = base_tdf[(base_tdf["buy_date"] >= lo) & (base_tdf["buy_date"] <= hi)].copy()
    if sub.empty:
        return {"fixed_80x": 1.0, "exit_chg_n": 0, "stTop1_delta_80x": 1.0}
    orig_r = sub["net_ret"].to_numpy(float)
    new_r = orig_r.copy()
    chg_n = 0
    for i, r in enumerate(sub.itertuples(index=False)):
        k = (str(r.sid), str(r.buy_date)[:10], str(r.code6).zfill(6))
        if k in blu and k in vlu and abs(vlu[k] - blu[k]) > 1e-6:
            new_r[i] = vlu[k]
            chg_n += 1
    deltas = new_r - orig_r
    fixed_x = float(np.prod(1.0 + new_r))
    if np.any(deltas > 1e-6):
        bi = int(np.argmax(deltas))
        st1_r = new_r.copy()
        st1_r[bi] = orig_r[bi]
        st1_x = float(np.prod(1.0 + st1_r))
    else:
        st1_x = fixed_x
    return {"fixed_80x": round(fixed_x, 2), "exit_chg_n": int(chg_n), "stTop1_delta_80x": round(st1_x, 2)}


def init_relay_gate5() -> dict[str, Any]:
    """Initialize S4.5+F061 baseline context & trade ledgers."""
    ctx = init_s45_context()
    base = ctx["base"]
    rp = base["raw_pit"]
    b2, b3 = assemble_with_hooks(ctx, _l4_f061_hook())
    rk2 = jwc.make_joint_rank_key(base["pm_h"], base["sp_h"], "arch_a")
    rk3 = jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")
    rb2 = fe.run_daybyday_forward_mirror(base["assets"], b2, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    rb3 = fe.run_daybyday_forward_mirror(base["assets"], b3, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])
    return {"ctx": ctx, "b2": b2, "b3": b3, "rb2": rb2, "rb3": rb3, "rk2": rk2, "rk3": rk3}


def eval_relay_variant(state: dict[str, Any], tag: str, grp: str, hooks: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Run full S4.5+F061 Gate 5 evaluation + luck strip + fixed-slot exit isolation."""
    ctx, b2, b3, rb2, rb3, rk2, rk3 = state["ctx"], state["b2"], state["b3"], state["rb2"], state["rb3"], state["rk2"], state["rk3"]
    base, rp = ctx["base"], ctx["base"]["raw_pit"]
    use_h = dict(hooks)
    if "l4" not in use_h:
        use_h.update(_l4_f061_hook())
    v2, v3 = assemble_with_hooks(ctx, use_h)
    r2 = fe.run_daybyday_forward_mirror(base["assets"], v2, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    r3 = fe.run_daybyday_forward_mirror(base["assets"], v3, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])
    hi_l = str(base["cal_l"][-1])

    m2 = fe.calc_full_d15_metrics(r2["dr"], r2["dr"], r2["c300"], r2["tdf"], r2["cal"], "2021-11-16", "2024-12-31")
    mis = fe.calc_full_d15_metrics(r2["dr"], r2["dr"], r2["c300"], r2["tdf"], r2["cal"], "2021-11-16", "2023-12-31")
    m24 = fe.calc_full_d15_metrics(r2["dr"], r2["dr"], r2["c300"], r2["tdf"], r2["cal"], "2024-01-01", "2024-12-31")
    m3 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2025-02-13", hi_l)
    m25 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2025-02-13", "2025-12-31")
    m26 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2026-01-01", hi_l)
    m2_120, _ = calc_120bps_daily_nav(r2, "2021-11-16", "2024-12-31")
    m3_120, _ = calc_120bps_daily_nav(r3, "2025-02-13", hi_l)
    oos26_120, _ = calc_120bps_daily_nav(r3, "2026-01-01", hi_l)
    d2_avg, _ = _dew_stats(r2["tdf"], "2021-11-16", "2024-12-31")
    d3_avg, _ = _dew_stats(r3["tdf"], "2025-02-13", hi_l)
    d26_avg, _ = _dew_stats(r3["tdf"], "2026-01-01", hi_l)

    lk2 = jwe._strip_luck_joint(base["assets"], b2, rb2["tdf"], v2, r2["tdf"], rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], base["zdjk_fn"], False, False, rp["mkt_amt_t"], rp["ice_3d_max"], False)
    lk3 = jwe._strip_luck_joint(base["assets"], b3, rb3["tdf"], v3, r3["tdf"], rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], base["zdjk_fn"], True, True, rp["mkt_amt_t"], rp["ice_3d_max"], True)
    sc = _strict_code_luck(ctx, v2, v3, {"lk2": lk2, "lk3": lk3, "r2_80x": m2["nav_80x"], "r3_80x": m3["nav_80x"], "oos26_80x": m26["nav_80x"]})
    fx2 = _fixed_slot_exit_nav(rb2["tdf"], b2, v2, "2021-11-16", "2024-12-31")
    fx3 = _fixed_slot_exit_nav(rb3["tdf"], b3, v3, "2025-02-13", hi_l)
    fx26 = _fixed_slot_exit_nav(rb3["tdf"], b3, v3, "2026-01-01", hi_l)

    row = {
        "group": grp, "tag": tag,
        "m2_n": m2["n"], "m2_wr%": m2["wr%"], "m2_plr": m2["plr"], "m2_dew%": d2_avg,
        "m2_80x": m2["nav_80x"], "m2_120x": m2_120, "m2_c300x": m2["c300_x"], "m2_ex300x": m2["geo_ex300_x"], "m2_mdd%": m2["mdd%"],
        "m2_stCasc": sc["m2_stCasc_code"], "m2_stTop1": sc["m2_stTop1_code"],
        "m2_fix80x": fx2["fixed_80x"], "m2_fixSt1": fx2["stTop1_delta_80x"], "m2_exChg": fx2["exit_chg_n"],
        "m2_drop": lk2["drop_n"], "m2_add": lk2["add_n"], "m2_casc": lk2["casc_n"],
        "is21_23x": mis["nav_80x"], "y24x": m24["nav_80x"], "y25x": m25["nav_80x"],
        "m3_n": m3["n"], "m3_wr%": m3["wr%"], "m3_plr": m3["plr"], "m3_dew%": d3_avg,
        "m3_80x": m3["nav_80x"], "m3_120x": m3_120, "m3_c300x": m3["c300_x"], "m3_ex300x": m3["geo_ex300_x"], "m3_mdd%": m3["mdd%"],
        "m3_stCasc": sc["m3_stCasc_code"], "m3_stTop1": sc["m3_stTop1_code"],
        "m3_fix80x": fx3["fixed_80x"], "m3_fixSt1": fx3["stTop1_delta_80x"], "m3_exChg": fx3["exit_chg_n"],
        "m3_drop": lk3["drop_n"], "m3_add": lk3["add_n"], "m3_casc": lk3["casc_n"],
        "oos26_n": m26["n"], "oos26_wr%": m26["wr%"], "oos26_plr": m26["plr"], "oos26_dew%": d26_avg,
        "oos26_80x": m26["nav_80x"], "oos26_120x": oos26_120, "oos26_c300x": m26["c300_x"], "oos26_ex300x": m26["geo_ex300_x"], "oos26_mdd%": m26["mdd%"],
        "oos26_stCasc": sc["oos26_stCasc_code"], "oos26_stTop1": sc["oos26_stTop1_code"],
        "oos26_fix80x": fx26["fixed_80x"], "oos26_fixSt1": fx26["stTop1_delta_80x"], "oos26_exChg": fx26["exit_chg_n"],
    }
    diffs: list[dict[str, Any]] = []
    for ep, lk in [("M2", lk2), ("M3", lk3)]:
        for k in lk["dr_list"]:
            diffs.append({"tag": tag, "epoch": ep, "kind": "DROP", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": lk["b_keys"][k][0], "ret80%": round(lk["b_keys"][k][1] * 100, 2)})
        for kd, lst in [("SWAP", lk["swaps"]), ("UNLOCK", lk["unlocks"]), ("CASCADE", lk["cascs"])]:
            for k in lst:
                diffs.append({"tag": tag, "epoch": ep, "kind": kd, "buy_date": k[0], "sid": k[1], "code6": k[2], "name": lk["v_keys"][k][0], "ret80%": round(lk["v_keys"][k][1] * 100, 2)})
    return row, diffs, {"r2": r2, "r3": r3, "v2": v2, "v3": v3, "lk2": lk2, "lk3": lk3}
