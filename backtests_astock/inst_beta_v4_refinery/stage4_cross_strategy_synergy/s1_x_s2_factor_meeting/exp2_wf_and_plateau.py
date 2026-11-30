#!/usr/bin/env python3
"""Exp 2 (S1 -> S2) Walk-Forward (2019->2026) and +/-20% weight plateau helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd

from exp2_helpers import s2_l
from s2_frontier_engine import summarize_full_blind, summarize_window, cost_pair
from s2_v4_seal_engine import build_dual_rail_blend, simulate_s2_v4


def run_exp2_eval_pair(env, sh_cfg: dict, bu_cfg: dict, w_sh: float, cid: str, ks_full, bc30: float, sc30: float, bc80: float | None = None, sc80: float | None = None, max_t: int | None = None):
    """Run S2 dual-rail simulation (and optionally 80bps) and return (st30, st80, bl30)."""
    sh30 = simulate_s2_v4(env, sh_cfg, bc30, sc30, ks_cache=ks_full, max_t=max_t)
    bu30 = simulate_s2_v4(env, bu_cfg, bc30, sc30, ks_cache=ks_full, max_t=max_t)
    bl30 = build_dual_rail_blend(sh30, bu30, w_sh, cid)
    st30 = summarize_full_blind(env, bl30, bc30, sc30)
    st80 = None
    if bc80 is not None and sc80 is not None:
        sh80 = simulate_s2_v4(env, sh_cfg, bc80, sc80, ks_cache=ks_full, max_t=max_t)
        bu80 = simulate_s2_v4(env, bu_cfg, bc80, sc80, ks_cache=ks_full, max_t=max_t)
        bl80 = build_dual_rail_blend(sh80, bu80, w_sh, cid)
        st80 = summarize_full_blind(env, bl80, bc80, sc80)
    return st30, st80, bl30


def extract_s2_year_metrics(st30: dict) -> tuple[int, int]:
    """Count years in 2016..2026 where CSI300 excess > 0."""
    yrs = st30.get("years", {})
    pos = sum(1 for v in yrs.values() if (v.get("excess") or 0.0) > 0.0)
    return int(pos), int(len(yrs))


def compute_non_tmt_pct(trades_df: pd.DataFrame, env) -> float:
    """Compute non-TMT trade share (%) using S2FrontierEnv causal SW1 matrix."""
    if trades_df is None or len(trades_df) == 0:
        return 100.0
    tmt_sw1 = {"电子", "计算机", "通信", "传媒"}
    import json
    from meeting_common import BASE
    sw1_names = json.loads((BASE / "s2_subbeta_rotation/w567a_entry_exit_hold_grid/_cache/_meta.json").read_text()).get("sw1_names", [])
    sw1_arr = getattr(env, "sw1", None)
    if sw1_arr is None or len(sw1_names) == 0:
        return 100.0
    d2i = {str(d)[:10]: i for i, d in enumerate(env.dates)}
    c2j = {str(t): j for j, t in enumerate(env.tickers)}
    is_tmt = []
    for _, r in trades_df.iterrows():
        ti = max(0, d2i.get(str(r["signal_date"])[:10], 0))
        ji = c2j.get(str(r["ticker"]), -1)
        if ji < 0:
            is_tmt.append(False)
        else:
            sid = int(sw1_arr[ti, ji])
            s_nm = str(sw1_names[sid]) if 0 <= sid < len(sw1_names) else ""
            is_tmt.append(s_nm in tmt_sw1)
    return round(float((1.0 - np.mean(is_tmt)) * 100.0), 1)


def run_exp2_plateau_and_wf(env, ks_full, sealed: dict, fam_specs: list[dict], best_spec: dict, base_st30: dict, base_bl30: dict, bc30: float, sc30: float) -> tuple[dict, dict]:
    """Run +/-20% weight plateau and true expanding Walk-Forward (2019->2026) for best Exp 2 family."""
    w_sh = float(sealed["w_shield"])
    w0 = float(best_spec["w"])
    plat_pts = []
    if w0 > 0:
        for mult in (0.8, 0.9, 1.0, 1.1, 1.2):
            wm = round(w0 * mult, 4)
            # build configs with scaled weight
            sh_c, bu_c = best_spec["make_cfgs"](wm)
            st30, _, bl30 = run_exp2_eval_pair(env, sh_c, bu_c, w_sh, f"{best_spec['id']}_m{mult}", ks_full, bc30, sc30)
            y_pos, y_tot = extract_s2_year_metrics(st30)
            plat_pts.append({
                "mult": mult, "w": wm,
                "ret_10y": st30["Full_10Y"]["ret"],
                "oos24": st30["OOS_24_26"]["ret"],
                "is16": st30["IS_16_23"]["ret"],
                "mdd": st30["Full_10Y"]["mdd"],
                "yr_beat": f"{y_pos}/{y_tot}",
                "beats_sealed_oos": bool(st30["OOS_24_26"]["excess"] > base_st30["OOS_24_26"]["excess"]),
                "beats_sealed_10y": bool(st30["Full_10Y"]["ret"] > base_st30["Full_10Y"]["ret"]),
            })
    else:
        plat_pts = [{"mult": 1.0, "w": 0.0, "ret_10y": base_st30["Full_10Y"]["ret"], "oos24": base_st30["OOS_24_26"]["ret"], "beats_sealed_oos": False, "beats_sealed_10y": False}]

    # True expanding Walk-Forward 2019->2026: select w on IS [2016..Y-1] maximizing IS return (subject to WR>=55%)
    runs_by_w = {}
    for sp in fam_specs:
        sh_c, bu_c = sp["make_cfgs"](sp["w"])
        st30, _, bl30 = run_exp2_eval_pair(env, sh_c, bu_c, w_sh, sp["id"], ks_full, bc30, sc30)
        runs_by_w[sp["w"]] = (st30, bl30)

    last_d = str(env.dates[-1])
    chosen_w = {}
    wf_chunks = []
    for yr in range(2019, 2027):
        best_w = fam_specs[0]["w"]
        best_sc = -1e12
        d_prev = f"{yr - 1}-12-31"
        for sp in fam_specs:
            _, bl_w = runs_by_w[sp["w"]]
            wm = summarize_window(env, bl_w, "2016-01-04", d_prev, bc30, sc30)
            if (wm.get("wr") or 0.0) >= 55.0 and (wm.get("ret") or -1e9) > best_sc:
                best_sc = float(wm["ret"])
                best_w = sp["w"]
        chosen_w[str(yr)] = best_w
        tr_y = runs_by_w[best_w][1]["trades"]
        y_sub = tr_y[(tr_y["entry_date"].astype(str) >= f"{yr}-01-01") & (tr_y["entry_date"].astype(str) <= f"{yr}-12-31")].copy()
        wf_chunks.append(y_sub)

    tr_2019_pre = runs_by_w[chosen_w["2019"]][1]["trades"]
    pre19 = tr_2019_pre[tr_2019_pre["entry_date"].astype(str) < "2019-01-01"].copy()
    df_wf_oos = pd.concat(wf_chunks, ignore_index=True) if wf_chunks else pd.DataFrame()
    df_wf_all = pd.concat([pre19] + wf_chunks, ignore_index=True) if wf_chunks else pre19

    m_wf19 = summarize_window(env, {"trades": df_wf_oos}, "2019-01-01", last_d, bc30, sc30)
    m_b19 = summarize_window(env, base_bl30, "2019-01-01", last_d, bc30, sc30)
    m_wfoos = summarize_window(env, {"trades": df_wf_oos}, "2024-01-02", last_d, bc30, sc30)
    m_boos = summarize_window(env, base_bl30, "2024-01-02", last_d, bc30, sc30)

    plateau_res = {
        "points": plat_pts,
        "all_beat_10y": all(p["beats_sealed_10y"] for p in plat_pts),
        "all_beat_oos": all(p["beats_sealed_oos"] for p in plat_pts),
    }
    wf_res = {
        "chosen_w_by_year": chosen_w,
        "wf_2019_2026_ret_pct": m_wf19.get("ret"),
        "wf_2019_2026_excess_pct": m_wf19.get("excess"),
        "base_2019_2026_ret_pct": m_b19.get("ret"),
        "base_2019_2026_excess_pct": m_b19.get("excess"),
        "wf_oos24_26_ret_pct": m_wfoos.get("ret"),
        "wf_oos24_26_excess_pct": m_wfoos.get("excess"),
        "base_oos24_26_ret_pct": m_boos.get("ret"),
        "base_oos24_26_excess_pct": m_boos.get("excess"),
        "wf_beats_sealed": bool((m_wf19.get("excess") or -1e9) > (m_b19.get("excess") or 0.0) and (m_wfoos.get("excess") or -1e9) > (m_boos.get("excess") or 0.0)),
    }
    return plateau_res, wf_res
