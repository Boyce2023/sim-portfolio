#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_task3_gate5.py — Task 3: Direct Rolling-PIT TGB Hooks (G1..G5) inside S4.5+F061 Gate 5."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_tgb_cross_score_20261213/track3_standalone_and_gate5"
LINE23_DIR = SIM / "backtests_astock/rd_tgb_top10_3lines_20261211/line23_atomic_inject_replace"
OLD_T3_DIR = SIM / "backtests_astock/rd_old_leader_rotation_20261211/track3_gate5_and_standalone"
for _p in (OUT_DIR, LINE23_DIR, OLD_T3_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _atomic_common import calc_120bps_daily_nav  # noqa: E402
from _atomic_joint_engine import assemble_with_hooks, init_s45_context  # noqa: E402
from _pit_tags import build_sfc_pit_master  # noqa: E402
from run_partA_gate5 import _l4_f061_hook, attach_tags_to_ctx_pit  # noqa: E402
from _t3_gate5_hooks import (  # noqa: E402
    build_nearline_rows, build_tgb_pit_maps, make_multipass_rerank_hooks,
    make_nearline_hooks, make_regime_hooks, make_veto_hooks,
)
import _fm_daybyday_engine as fe  # noqa: E402
import _jw_common as jwc  # noqa: E402
import _jw_eval as jwe  # noqa: E402


def _strip_m3_sub(base: dict[str, Any], v3: pd.DataFrame, rk3: Any, blk_dc: list[tuple[str, str]], lo: str, hi: str) -> float:
    rp = base["raw_pit"]
    bset = set(blk_dc)
    m_dc = pd.Series(list(zip(v3["buy_date"].astype(str).str[:10], v3["code6"].astype(str).str.zfill(6)))).isin(bset).to_numpy(bool)
    rs = fe.run_daybyday_forward_mirror(
        base["assets"], v3[~m_dc], rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080",
        zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True,
        mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"],
    )
    return fe.calc_full_d15_metrics(rs["dr"], rs["dr"], rs["c300"], rs["tdf"], rs["cal"], lo, hi)["nav_80x"]


def eval_one_gate5(
    ctx: dict[str, Any], b3: pd.DataFrame, rb3: dict, tag: str, grp: str, hooks: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate one Gate 5 hook over M3_Live2Y, 26OOS, LongWin, and DenseWin."""
    use_h = dict(hooks)
    if "l4" not in use_h:
        use_h.update(_l4_f061_hook())
    base = ctx["base"]
    rp = base["raw_pit"]
    _, v3 = assemble_with_hooks(ctx, use_h)
    rk3 = jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")
    r3 = fe.run_daybyday_forward_mirror(
        base["assets"], v3, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080",
        zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True,
        mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"],
    )
    m3 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2025-02-13", "2026-12-03")
    m26 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2026-01-01", "2026-12-03")
    mlw = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2025-12-16", "2026-12-03")
    mdw = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2026-10-19", "2026-12-03")
    m3_120, _ = calc_120bps_daily_nav(r3, "2025-02-13", "2026-12-03")
    oos26_120, _ = calc_120bps_daily_nav(r3, "2026-01-01", "2026-12-03")
    lw_120, _ = calc_120bps_daily_nav(r3, "2025-12-16", "2026-12-03")
    dw_120, _ = calc_120bps_daily_nav(r3, "2026-10-19", "2026-12-03")

    lk3 = jwe._strip_luck_joint(
        base["assets"], b3, rb3["tdf"], v3, r3["tdf"], rk3, base["cal_l"], base["prev_all"],
        rp["hs300_map"], base["zdjk_fn"], True, True, rp["mkt_amt_t"], rp["ice_3d_max"], True,
    )
    pos_adds = [k for k in sorted(lk3["ad_list"], key=lambda x: lk3["v_keys"][x][1], reverse=True) if lk3["v_keys"][k][1] > 0]
    casc_dc = [(k[0], k[2]) for k in lk3["cascs"]]
    top1_dc = [(k[0], k[2]) for k in pos_adds[:1]]
    m3_stc = _strip_m3_sub(base, v3, rk3, casc_dc, "2025-02-13", "2026-12-03") if casc_dc else m3["nav_80x"]
    m3_st1 = _strip_m3_sub(base, v3, rk3, top1_dc, "2025-02-13", "2026-12-03") if top1_dc else m3["nav_80x"]
    lw_c = [p for p in casc_dc if p[0] >= "2025-12-16"]
    lw_stc = _strip_m3_sub(base, v3, rk3, lw_c, "2025-12-16", "2026-12-03") if lw_c else mlw["nav_80x"]
    dw_c = [p for p in casc_dc if p[0] >= "2026-10-19"]
    dw_stc = _strip_m3_sub(base, v3, rk3, dw_c, "2026-10-19", "2026-12-03") if dw_c else mdw["nav_80x"]

    row = {
        "group": grp, "tag": tag,
        "m3_n": m3["n"], "m3_wr%": m3["wr%"], "m3_plr": m3["plr"], "m3_80x": m3["nav_80x"], "m3_120x": m3_120,
        "m3_mdd%": m3["mdd%"], "m3_stCasc_80x": m3_stc, "m3_stTop1_80x": m3_st1,
        "m3_drop": lk3["drop_n"], "m3_add": lk3["add_n"], "m3_swap": lk3["swap_n"], "m3_casc": lk3["casc_n"],
        "oos26_n": m26["n"], "oos26_80x": m26["nav_80x"], "oos26_120x": oos26_120, "oos26_mdd%": m26["mdd%"],
        "lw_n": mlw["n"], "lw_wr%": mlw["wr%"], "lw_80x": mlw["nav_80x"], "lw_120x": lw_120, "lw_mdd%": mlw["mdd%"], "lw_stCasc_80x": lw_stc,
        "dw_n": mdw["n"], "dw_wr%": mdw["wr%"], "dw_80x": mdw["nav_80x"], "dw_120x": dw_120, "dw_mdd%": mdw["mdd%"], "dw_stCasc_80x": dw_stc,
    }
    diffs = []
    for k in lk3["dr_list"]:
        diffs.append({"group": grp, "tag": tag, "kind": "DROP", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": lk3["b_keys"][k][0], "ret80%": round(lk3["b_keys"][k][1] * 100, 2)})
    for kd, lst in [("SWAP", lk3["swaps"]), ("UNLOCK", lk3["unlocks"]), ("CASCADE", lk3["cascs"])]:
        for k in lst:
            diffs.append({"group": grp, "tag": tag, "kind": kd, "buy_date": k[0], "sid": k[1], "code6": k[2], "name": lk3["v_keys"][k][0], "ret80%": round(lk3["v_keys"][k][1] * 100, 2)})
    return row, diffs


def build_gate5_cases(ctx: dict[str, Any], st_lu: dict, reg_lu: dict) -> list[tuple[str, str, dict[str, Any]]]:
    """Construct all G1..G5 Gate 5 hook cases (preserving L4 F061 across all cases)."""
    near_sa = build_nearline_rows(ctx, st_lu, lambda r: (r is not None) and (r["strict_grade"] in ("S", "A")))
    near_sab = build_nearline_rows(ctx, st_lu, lambda r: (r is not None) and (r["strict_grade"] in ("S", "A", "B")))
    near_raw2 = build_nearline_rows(ctx, st_lu, lambda r: (r is not None) and (r["raw_n_bull"] >= 2))
    print(f"[NearLine Counts] SA={len(near_sa)}, SAB={len(near_sab)}, raw_bull>=2={len(near_raw2)}", flush=True)

    cases: list[tuple[str, str, dict[str, Any]]] = [("00_BASE_S45_F061", "BASE", {})]
    cases += [
        ("G1a_tie_strict_net", "G1_Rerank", make_multipass_rerank_hooks(ctx, st_lu, lambda r: float(r["strict_net_score"]) if r else 0.0)),
        ("G1b_tie_rel_net", "G1_Rerank", make_multipass_rerank_hooks(ctx, st_lu, lambda r: float(r["rel_net_score"]) if r else 0.0)),
        ("G1c_tie_raw_bull", "G1_Rerank", make_multipass_rerank_hooks(ctx, st_lu, lambda r: float(r["raw_n_bull"]) if r else 0.0)),
        ("G2a_veto_strict_avoid_neg", "G2_BearVeto", make_veto_hooks(st_lu, lambda r: (r is not None) and (r["strict_avoid_pts"] < 0))),
        ("G2b_veto_strict_grade_avoid", "G2_BearVeto", make_veto_hooks(st_lu, lambda r: (r is not None) and (r["strict_grade"] == "避坑"))),
        ("G2c_veto_strict_avoid_or_div", "G2_BearVeto", make_veto_hooks(st_lu, lambda r: (r is not None) and (r["strict_grade"] in ("避坑", "分歧")))),
        ("G2d_veto_raw_bear_ge2", "G2_BearVeto", make_veto_hooks(st_lu, lambda r: (r is not None) and (r["raw_n_bear"] >= 2))),
        ("G2e_veto_raw_bear_ge1", "G2_BearVeto", make_veto_hooks(st_lu, lambda r: (r is not None) and (r["raw_n_bear"] >= 1))),
        ("G3a_veto_th_fade", "G3_Theme", make_veto_hooks(st_lu, lambda r: (r is not None) and (r["stock_th_fade_flag"] == 1))),
        ("G3b_veto_th_raw_neg", "G3_Theme", make_veto_hooks(st_lu, lambda r: (r is not None) and (r["stock_th_raw_net"] < 0))),
        ("G3c_tie_th_main", "G3_Theme", make_multipass_rerank_hooks(ctx, st_lu, lambda r: (float(r["stock_th_main"]) * 100.0 + float(r["stock_th_strict_net"])) if r else 0.0)),
        ("G3d_tie_th_rnet", "G3_Theme", make_multipass_rerank_hooks(ctx, st_lu, lambda r: float(r["stock_th_raw_net"]) if r else 0.0)),
        ("G4a_near_SA_empty_wide", "G4_NearLine", make_nearline_hooks(near_sa, "empty_wide")),
        ("G4b_near_SA_empty_norm", "G4_NearLine", make_nearline_hooks(near_sa, "empty_norm")),
        ("G4c_near_SA_compete_r1", "G4_NearLine", make_nearline_hooks(near_sa, "compete_r1")),
        ("G4d_near_SAB_empty_wide", "G4_NearLine", make_nearline_hooks(near_sab, "empty_wide")),
        ("G4e_near_raw2_empty_wide", "G4_NearLine", make_nearline_hooks(near_raw2, "empty_wide")),
        ("G4f_near_raw2_empty_norm", "G4_NearLine", make_nearline_hooks(near_raw2, "empty_norm")),
        ("G4g_near_raw2_compete_r1", "G4_NearLine", make_nearline_hooks(near_raw2, "compete_r1")),
        ("G5a_reg_m4_pause_1to2", "G5_Regime", make_regime_hooks(reg_lu, lambda g: (g is not None) and (g["mkt_strict_regime_net"] <= -4), ("12",))),
        ("G5b_reg_m4_pause_L1", "G5_Regime", make_regime_hooks(reg_lu, lambda g: (g is not None) and (g["mkt_strict_regime_net"] <= -4), ("L1",))),
        ("G5c_reg_m4_pause_12_L1", "G5_Regime", make_regime_hooks(reg_lu, lambda g: (g is not None) and (g["mkt_strict_regime_net"] <= -4), ("12", "L1"))),
        ("G5d_reg_m6_pause_1to2", "G5_Regime", make_regime_hooks(reg_lu, lambda g: (g is not None) and (g["mkt_strict_regime_net"] <= -6), ("12",))),
        ("G5e_reg_m6_pause_L1", "G5_Regime", make_regime_hooks(reg_lu, lambda g: (g is not None) and (g["mkt_strict_regime_net"] <= -6), ("L1",))),
        ("G5f_reg_m6_pause_12_L1", "G5_Regime", make_regime_hooks(reg_lu, lambda g: (g is not None) and (g["mkt_strict_regime_net"] <= -6), ("12", "L1"))),
        ("G5g_reg_raw_m2_pause_12_L1", "G5_Regime", make_regime_hooks(reg_lu, lambda g: (g is not None) and ((g["mkt_raw_att"] - g["mkt_raw_dfn"]) <= -2), ("12", "L1"))),
    ]
    return cases


def main() -> None:
    t0 = time.time()
    sfc_df, _, maps = build_sfc_pit_master()
    ctx = init_s45_context()
    ctx["pit"] = attach_tags_to_ctx_pit(ctx, sfc_df, maps)
    st_lu, reg_lu = build_tgb_pit_maps()
    base, rp = ctx["base"], ctx["base"]["raw_pit"]
    _, b3 = assemble_with_hooks(ctx, _l4_f061_hook())
    rk3 = jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")
    rb3 = fe.run_daybyday_forward_mirror(base["assets"], b3, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])

    cases = build_gate5_cases(ctx, st_lu, reg_lu)
    rows, diffs = [], []
    for tag, grp, hooks in cases:
        r, df_d = eval_one_gate5(ctx, b3, rb3, tag, grp, hooks)
        rows.append(r)
        diffs.extend(df_d)
        print(f"[{tag:30s}] M3={r['m3_80x']:10.2f}(stC {r['m3_stCasc_80x']:10.2f}|st1 {r['m3_stTop1_80x']:10.2f}|120 {r['m3_120x']:9.2f}|-{r['m3_drop']}/+{r['m3_add']}) 26={r['oos26_80x']:6.2f} LW={r['lw_80x']:6.2f}(stC {r['lw_stCasc_80x']:6.2f}) DW={r['dw_80x']:5.2f}", flush=True)

    pd.DataFrame(rows).to_csv(OUT_DIR / "gate5_tgb_s45_hooks.csv", index=False)
    pd.DataFrame(diffs).to_csv(OUT_DIR / "gate5_trade_diffs.csv", index=False)
    print(f"[Task 3 DONE in {time.time()-t0:.1f}s] cases={len(rows)} diffs={len(diffs)}", flush=True)


if __name__ == "__main__":
    main()
