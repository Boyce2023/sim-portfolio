#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w7a_step3_helpers.py — Lightweight IS+VAL discovery helpers for Step 3 (zero VAULT access)."""
from __future__ import annotations

import gc
import sys
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from _w7a_common import CACHE_DIR, IS_HI, IS_LO, VAL_HI, VAL_LO, W3B_DIR, W4B_DIR, W5_DIR, calc_csi300_excess, gcol, slice_d15_metrics
from _w7a_graft_lib import build_w6b_queue, graft_delta, build_pol_amp_delta_and_holds

for _p in (str(W5_DIR), str(W4B_DIR.parent), str(W4B_DIR.parent / "wave2_astock_thermometer/track_erbo_thermo")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _coev_engine as ce  # noqa: E402
import w5_sim_engine as sim_e  # noqa: E402
from run_erbo_r1_to_r9 import E2_EXITS  # noqa: E402


def eval_erbo_iv_grafts(cal_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Evaluate G8 (W6A Dual/Scis) and Policy Super-Amplifier on ERBO strictly in IS+VAL_EX924 (<700 MB RSS)."""
    de_s3 = pd.read_parquet(CACHE_DIR / "s3p_iv_erbo.parquet")
    all_c = pq.ParquetFile(W3B_DIR / "_cache/pool_erbo_is.parquet").schema_arrow.names
    f_cols = [c for c in all_c if c.startswith("f_") or c in ("sig_date", "code", "ticker", "pit_name", "best_theme", "t0_p_in", "t1_p_in", "t0_sell_c_str", "t1_buyable_open")]
    df_f = pd.concat([pd.read_parquet(W3B_DIR / "_cache/pool_erbo_is.parquet", columns=f_cols),
                      pd.read_parquet(W3B_DIR / "_cache/pool_erbo_val.parquet", columns=f_cols)], ignore_index=True)
    df_f = df_f.loc[:, ~df_f.columns.duplicated()]
    df_f = df_f[df_f["sig_date"].astype(str) <= VAL_HI].sort_values(["sig_date", "code"]).reset_index(drop=True)
    assert len(df_f) == len(de_s3)
    for c in de_s3.columns:
        if c not in df_f.columns:
            df_f[c] = de_s3[c].to_numpy()
    del de_s3; gc.collect()

    gate = df_f["erbo_gate"].to_numpy(bool)
    base_sc = gcol(df_f, "sc_w4b_erbo_base")
    out_b = ce.precompute_exit_outcomes(df_f, "OPEN", E2_EXITS["BASE"])
    cal_iv = cal_df[cal_df["date"].astype(str) <= VAL_HI].reset_index(drop=True)

    rows = []
    configs = [
        ("ERBO_Base_Ref", np.zeros(len(df_f)), 89.5),
        ("G8_W6A_Base_into_ERBO", graft_delta(df_f, "w6a_base", scale=0.80), 89.5),
        ("HA_ERBO_PolAmp_Score", build_pol_amp_delta_only(df_f, scale=0.80), 89.5),
    ]
    for nm, dlt, thr in configs:
        df_f["_sc"] = np.round(np.clip(base_sc + dlt, 0.0, 100.0), 1)
        sim = ce.run_single_slot_sim(df_f, out_b, cal_iv, "_sc", thr, "tie_thermo", gate, IS_LO, VAL_HI, rt_bps=30, cd_stop=3, cd_all=1, exclude_924=False)
        sim_ex = ce.run_single_slot_sim(df_f, out_b, cal_iv, "_sc", thr, "tie_thermo", gate, VAL_LO, VAL_HI, rt_bps=30, cd_stop=3, cd_all=1, exclude_924=True)
        m_is = ce.compute_metrics(sim, IS_LO, IS_HI)
        m_val = ce.compute_metrics(sim_ex, VAL_LO, VAL_HI)
        m_iv = ce.compute_metrics(sim, IS_LO, VAL_HI)
        rows.append({
            "exp_id": nm, "group": "ERBO_Target", "base": "E2_ERBO", "thr": thr,
            "is_mult": round(m_is["mult"], 4), "is_n": int(m_is["n"]), "is_wr": round(m_is["wr_pct"], 1),
            "val_ex924": round(m_val["mult"], 4), "val_n": int(m_val["n"]), "val_wr": round(m_val["wr_pct"], 1),
            "iv_mult": round(m_iv["mult"], 4), "iv_mdd": round(m_iv["mdd_pct"], 2), "iv_calmar": round(m_iv["calmar"], 2),
        })
    del df_f, out_b; gc.collect()
    return rows


def build_pol_amp_delta_only(df: pd.DataFrame, scale: float = 1.0) -> np.ndarray:
    from _w7a_common import pwl
    s1_15 = gcol(df, "pol_amp_s1_win15", 0.0)
    mac5 = gcol(df, "pol_amp_macro_5d", 0.0)
    tm = gcol(df, "pol_amp_tech_match", 0.0)
    crk5 = gcol(df, "pol_amp_crack_5d", 0.0)
    d = (pwl(s1_15, [0.0, 1.0, 2.0], [0.0, 1.4, 2.0])
         + pwl(mac5, [0.0, 1.5, 4.0, 8.0], [0.0, 0.8, 1.8, 2.4])
         + pwl(tm, [0.0, 1.5, 4.0], [0.0, 0.8, 1.5])
         - pwl(crk5, [0.0, 1.0, 2.5], [0.0, 0.8, 1.8]))
    return np.round(scale * d, 1)


def run_iv_case(
    exp_id: str, group: str, base_lbl: str,
    hub: dict[str, Any], siphon: dict[str, Any], tags: dict[tuple[int, int], bool],
    dfs: dict[str, pd.DataFrame], sc_map: dict[str, np.ndarray],
    active_fams: tuple[str, ...], thrs: dict[str, float],
    holds: dict[str, int], prio: tuple[str, ...],
    idle_fams: tuple[str, ...] = (), per_sig_hold: dict[tuple[str, int, int], int] | None = None,
) -> dict[str, Any]:
    q_v3 = {}
    for f in ("S1", "S2", "S3", "S4"):
        if f in active_fams:
            df_tmp = dfs[f.lower()].copy()
            df_tmp["sc_run"] = sc_map[f.lower()]
            q_v3[f] = sim_e.build_fam_queue_w5(df_tmp, f, hub, "sc_run", thrs[f], end_cutoff=VAL_HI)
    sq = {"W6B": build_w6b_queue(dfs["w6b"], hub, sc_map["w6b"], min_thr=min(54.0, thrs.get("W6B", 59.0)))} if "W6B" in active_fams else None
    hc = {"mode": "FIXED", "holds": holds}
    ec = {"mode": "FIXED", "per_sig_hold": per_sig_hold or {}}
    res = sim_e.run_w5_sim(hub, siphon, q_v3, tags, sq, active_fams, IS_LO, VAL_HI, 30.0, "fusion", thrs, hc, ec, None, prio_order=prio, idle_fill_fams=idle_fams)
    mi = slice_d15_metrics(res, IS_LO, IS_HI)
    mv = slice_d15_metrics(res, VAL_LO, VAL_HI, exclude_924=True)
    miv = slice_d15_metrics(res, IS_LO, VAL_HI)
    ex_iv = calc_csi300_excess(res, IS_LO, VAL_HI)
    sc_cnt = {str(k): int(v) for k, v in res["trades"]["strat"].value_counts().to_dict().items()} if not res["trades"].empty else {}
    return {
        "exp_id": exp_id, "group": group, "base": base_lbl, "thr": str(thrs),
        "is_mult": round(mi["mult"], 4), "is_n": int(mi["n"]), "is_wr": round(mi["wr_pct"], 1),
        "val_ex924": round(mv["mult"], 4), "val_n": int(mv["n"]), "val_wr": round(mv["wr_pct"], 1),
        "iv_mult": round(miv["mult"], 4), "iv_mdd": round(miv["mdd_pct"], 2), "iv_calmar": round(miv["calmar"], 2),
        "iv_csi300_ex": ex_iv, "strat_counts": sc_cnt,
    }
