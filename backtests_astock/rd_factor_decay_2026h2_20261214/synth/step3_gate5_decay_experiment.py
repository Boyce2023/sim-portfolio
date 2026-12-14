#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_gate5_decay_experiment.py — Full-portfolio Gate 5 forward-mirror contrast experiment."""
from __future__ import annotations

import json, os, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
for _p in (
    HERE,
    SIM / "backtests_astock/rd_tgb_top10_3lines_20261211/line23_atomic_inject_replace",
    SIM / "backtests_astock/rd_old_leader_rotation_20261211/track3_gate5_and_standalone",
    SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit",
    SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _atomic_joint_engine import assemble_with_hooks, init_s45_context  # noqa: E402
from run_partA_gate5 import _l4_f061_hook  # noqa: E402
from step2_gate5_baseline_decomp import eval_gate5_windows  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _jw_common as jwc  # noqa: E402
import _jw_eval as jwe  # noqa: E402


def _make_s23_drop(cols: list[str]):
    import pickle
    p23_c = pickle.load(open(SIM / "backtests_astock/rd_factor_decay_2026h2_20261214/ten_cm/_cache/pool_2to3.pkl", "rb"))
    lu_h = {(str(r.dt)[:10], str(r.c6).zfill(6)): {c: float(getattr(r, c, 0.0) or 0.0) for c in cols} for r in p23_c["df_h"].itertuples(index=False)}
    lu_t = {(str(r.dt)[:10], str(r.c6).zfill(6)): {c: float(getattr(r, c, 0.0) or 0.0) for c in cols} for r in p23_c["df_tf"].itertuples(index=False)}
    def _hook(df_h, p23h, df_tf, p23t):
        sh = df_h["base_sc"].to_numpy(float).copy()
        st = df_tf["base_sc"].to_numpy(float).copy()
        for i, (d, c6) in enumerate(zip(df_h["dt"].astype(str).str[:10], df_h["c6"].astype(str).str.zfill(6))):
            rec = lu_h.get((d, c6))
            if rec:
                sh[i] -= sum(rec.values())
        for i, (d, c6) in enumerate(zip(df_tf["dt"].astype(str).str[:10], df_tf["c6"].astype(str).str.zfill(6))):
            rec = lu_t.get((d, c6))
            if rec:
                st[i] -= sum(rec.values())
        return sh, st, None, None
    return {"s23": _hook}


def _make_s34_drop(cols: list[str]):
    def _hook(df34, p34):
        sc = (df34["base_sc"] - df34["f_T17_to_out"] - df34["f_U01_pos20"] + np.where(df34["pos20_d0"] <= 0.50, 5.0, 0.0)).to_numpy(float)
        for c in cols:
            sc = sc - df34[c].fillna(0.0).to_numpy(float)
        return sc, None
    return {"s34": _hook}


def _make_s45_drop(cols: list[str]):
    def _hook(df45, p45):
        sc = (df45["base_sc"] - (df45["f45_lhb_lh3"] + df45["f45_left_obc_turn"] + 0.5 * df45["f45_lhb_quant_sell"])).to_numpy(float)
        for c in cols:
            sc = sc - df45[c].fillna(0.0).to_numpy(float)
        return sc, None
    return {"s45": _hook}


def _make_sh_drop(cols: list[str]):
    def _hook(hv, psh):
        d = np.zeros(len(hv), dtype=float)
        for c in cols:
            if c in hv.columns:
                d = d - hv[c].fillna(0.0).to_numpy(float)
        return d, None
    return {"shigh": _hook}


def _make_l2_drop_nolead():
    def _hook(df, psub, is_live, km, sc):
        sc_pre = df["score_pre_c2"].to_numpy(float).copy()
        rk_new = np.where(df["amt_rk"] == 1, 1.0, np.where(df["amt_rk"] == 2, 0.6, 0.3))
        d_core = 3.0 * np.interp(df["p_zt_cnt"].to_numpy(float), [1.0, 3.0, 6.0], [0.0, 0.7, 1.0]) * (rk_new - df["rk_wt"].to_numpy(float))
        sc_pre = sc_pre + d_core / 5.979453827899261 * 10.0 - df["d_nolead"].fillna(0.0).to_numpy(float)
        fs = df["fund_same_chg"].fillna(0.0).to_numpy(float)
        c2_ok = df["l2_c2_ok"].to_numpy(bool) if (not is_live) else (fs < 8.0)
        km2 = (sc_pre >= 70.0) & c2_ok
        c2_el = df["l2_c2_yield_elig"].fillna(False).to_numpy(bool)
        sc_out = np.where((sc_pre >= 70.0) & c2_el, np.maximum(70.01, sc_pre - 5.0), sc_pre)
        return km2, sc_out
    return {"l2": _hook}


def _luck_summary(
    base: dict[str, Any], b2_0: pd.DataFrame, r2_0: dict[str, Any], b3_0: pd.DataFrame, r3_0: dict[str, Any],
    b2_v: pd.DataFrame, r2_v: dict[str, Any], b3_v: pd.DataFrame, r3_v: dict[str, Any], rk2: Any, rk3: Any,
) -> dict[str, Any]:
    rp = base["raw_pit"]
    lk2 = jwe._strip_luck_joint(
        base["assets"], b2_0, r2_0["tdf"], b2_v, r2_v["tdf"], rk2, base["cal_h"], base["prev_all"],
        rp["hs300_map"], None, False, False, rp["mkt_amt_t"], rp["ice_3d_max"], False,
    )
    lk3 = jwe._strip_luck_joint(
        base["assets"], b3_0, r3_0["tdf"], b3_v, r3_v["tdf"], rk3, base["cal_l"], base["prev_all"],
        rp["hs300_map"], base["zdjk_fn"], True, True, rp["mkt_amt_t"], rp["ice_3d_max"], True,
    )
    return {
        "m2_drop": lk2["drop_n"], "m2_add": lk2["add_n"], "m2_casc": lk2["casc_n"],
        "m2_stripCasc_80x": lk2["stripCasc_80x"], "m2_stripTop1_80x": lk2["stripTop1_80x"],
        "m3_drop": lk3["drop_n"], "m3_add": lk3["add_n"], "m3_casc": lk3["casc_n"],
        "m3_stripCasc_80x": lk3["stripCasc_80x"], "m3_stripCasc_26x": lk3["stripCasc_26x"],
        "m3_stripTop1_80x": lk3["stripTop1_80x"], "m3_stripTop1_26x": lk3["stripTop1_26x"],
    }


def main() -> None:
    t0 = time.time()
    ctx = init_s45_context()
    base = ctx["base"]
    rp = base["raw_pit"]
    hi_l = str(base["cal_l"][-1])
    rk2 = jwc.make_joint_rank_key(base["pm_h"], base["sp_h"], "arch_a")
    rk3 = jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")

    def _run(hooks: dict[str, Any]):
        b2, b3 = assemble_with_hooks(ctx, hooks)
        r2 = fe.run_daybyday_forward_mirror(base["assets"], b2, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
        r3 = fe.run_daybyday_forward_mirror(base["assets"], b3, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])
        return b2, b3, r2, r3

    l4_base = _l4_f061_hook()
    l4_no_zt60 = _l4_f061_hook(zt60_drop_cond=lambda psub: np.ones(len(psub), dtype=bool))
    variants = [
        ("V0_BASE_S45_F061", "现役S4.5+F061全仓基线", l4_base),
        ("V1_DROP_L4_F04_zt60", "只删20cm唯一双维衰退候选L4_F04_zt60", l4_no_zt60),
        ("V2_DROP_10CM_DIMA_WARN", "只删10cm母池反转4项(3to4 T09+4to5 dow_mon+shigh pelo+2to3 P2_4)", {
            **l4_base, **_make_s34_drop(["f_T09_seal_early"]), **_make_s45_drop(["f45_env_dow_mon"]),
            **_make_sh_drop(["f_pelo_dom"]), **_make_s23_drop(["f_P2_4"]),
        }),
        ("V3_DROP_ALL_SUSPECTS", "联合删全系统所有高关注衰退项(V1+V2+L2_dNolead)", {
            **l4_no_zt60, **_make_s34_drop(["f_T09_seal_early"]), **_make_s45_drop(["f45_env_dow_mon"]),
            **_make_sh_drop(["f_pelo_dom"]), **_make_s23_drop(["f_P2_4"]), **_make_l2_drop_nolead(),
        }),
        ("V4_RAW_LOO_TRAP", "后视镜陷阱对照(盲删7月后表面LOO正增项: 2to3 P4_2+4to5 dow_thufri+L4 F04)", {
            **l4_no_zt60, **_make_s23_drop(["f_P4_2"]), **_make_s45_drop(["f45_env_dow_thufri"]),
        }),
    ]

    b2_0, b3_0, r2_0, r3_0 = _run(variants[0][2])
    out = {"cutoff": hi_l, "variants": {}}
    for vtag, desc, hooks in variants:
        if vtag == "V0_BASE_S45_F061":
            b2, b3, r2, r3 = b2_0, b3_0, r2_0, r3_0
            lk = {"m2_drop": 0, "m2_add": 0, "m2_casc": 0, "m2_stripCasc_80x": None, "m2_stripTop1_80x": None,
                  "m3_drop": 0, "m3_add": 0, "m3_casc": 0, "m3_stripCasc_80x": None, "m3_stripCasc_26x": None,
                  "m3_stripTop1_80x": None, "m3_stripTop1_26x": None}
        else:
            b2, b3, r2, r3 = _run(hooks)
            lk = _luck_summary(base, b2_0, r2_0, b3_0, r3_0, b2, r2, b3, r3, rk2, rk3)
        wins = eval_gate5_windows(r2, r3, hi_l)
        # Drop by_sid inside variants json to keep compact, preserve in baseline
        if vtag != "V0_BASE_S45_F061":
            for w in wins.values():
                w.pop("by_sid", None)
        out["variants"][vtag] = {"desc": desc, "windows": wins, "luck": lk}
        w1, w2, w3, w4 = wins["P1_Old"], wins["P2_2025"], wins["P3_1Y"], wins["P4_Recent"]
        print(f"[{vtag:22s}] P1={w1['nav_80x']:8.1f}x(MDD{w1['mdd%']:5.1f}%) | P2={w2['nav_80x']:6.1f}x | P3_1Y={w3['nav_80x']:7.1f}x(ex300={w3['geo_ex300_x']:7.1f}x) | P4={w4['nav_80x']:5.2f}x(WR{w4['wr%']:4.1f}%,st1={w4['stripTop1_x']:5.2f}x) | M2_stCasc={lk['m2_stripCasc_80x']} M3_stCasc={lk['m3_stripCasc_80x']} M3_26stCasc={lk['m3_stripCasc_26x']}", flush=True)

    (HERE / "gate5_decay_experiment.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
