#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w5_r9_final_lock.py — Final R9 IS+VAL Check & Roster Freeze (ZERO VAULT PEEK)."""
from __future__ import annotations

import gzip
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W5_DIR = Path(__file__).resolve().parent
if str(W5_DIR) not in sys.path:
    sys.path.insert(0, str(W5_DIR))

import w5_sim_engine as sim_e  # noqa: E402
import w5_r5_to_r8_merge_and_exits as r58  # noqa: E402
import w5_r8_r9_synthesis_and_lock as r89  # noqa: E402
import wave2b_coev_harness as harn  # noqa: E402
import run_s2_wave2b_10rounds as rs2  # noqa: E402
import run_s3_wave2b_10rounds as rs3  # noqa: E402
import run_s4_wave2b_10rounds as rs4  # noqa: E402
import w3b_engine as eng  # noqa: E402
import w3b_r1_to_r9 as r19  # noqa: E402

CACHE_DIR = W5_DIR / "_cache"
VAL_HI = "2025-06-30"


def main() -> None:
    t0 = time.time()
    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    with gzip.open(CACHE_DIR / "w5_slim_t2_iv.pkl.gz", "rb") as f:
        slim_ctx = pickle.load(f)
    dfs = {f: pd.read_parquet(CACHE_DIR / f"w5_iv_{f.lower()}.parquet") for f in ("S1", "S2", "S3", "S4")}
    df_eb = pd.read_parquet(CACHE_DIR / "w5_iv_erbo.parquet")
    df_cm = pd.read_parquet(CACHE_DIR / "w5_iv_cm20.parquet")
    tags = eng.load_mapped_tags(hub, dfs)

    s2_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    s3_2a_t = rs3.build_stage_candidates()["R7_Thm_A_Lock"]["terms"]
    s4_t = rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]

    dfs["S1"]["sc_orig"] = sim_e.gcol(dfs["S1"], "sc_C_sector_leader", np.nan)
    dfs["S2"]["sc_orig_raw"] = sim_e.gcol(dfs["S2"], "sc_orig", np.nan)
    dfs["S2"]["sc_2b"] = harn.score_from_terms(dfs["S2"], "sc_orig_raw", s2_t, 1.0)
    is_20_s2 = dfs["S2"]["ticker"].astype(str).str.startswith(("300", "301", "688", "689")).to_numpy(np.float64)
    lhasa10 = r19.pwl(sim_e.gcol(dfs["S2"], "d3_lhasa_max_10d", 0.0), [0.10, 0.22, 0.35], [0.0, -0.5, -1.3])
    dfs["S2"]["sc_w3b_lhasa20"] = dfs["S2"]["sc_2b"] + np.where(is_20_s2 > 0.5, lhasa10, 0.3 * lhasa10)

    dfs["S3"]["sc_orig"] = sim_e.gcol(dfs["S3"], "score", np.nan)
    dfs["S3"]["sc_2a"] = harn.score_from_terms(dfs["S3"], "score", s3_2a_t, 1.0)
    _, dfs["S3"]["sc_w3b_sec"] = r19.score_s3_w3b(dfs["S3"], s3_2a_t, 1.0)
    dfs["S4"]["sc_orig_raw"] = sim_e.gcol(dfs["S4"], "orig_sc", np.nan)
    dfs["S4"]["sc_2b"] = harn.score_from_terms(dfs["S4"], "sc_orig_raw", s4_t, 1.0)

    specs = r89.get_wave5_term_specs()
    mu_map = json.loads((CACHE_DIR / "r8_r9_locked_candidates.json").read_text())["mu_map"]

    g_eb_elite = df_eb["_gate"].to_numpy(bool) & ((sim_e.gcol(df_eb, "mr_any_q1") > 0.5) | (sim_e.gcol(df_eb, "mr_any_q2") > 0.5)) & (sim_e.gcol(df_eb, "mr_any_brk") < 0.5) & (sim_e.gcol(df_eb, "sfc_dist_ma20", -1.0) > 0.0)
    g_cm_bcn = df_cm["_gate"].to_numpy(bool) & ((sim_e.gcol(df_cm, "mr_any_q1") > 0.5) | (sim_e.gcol(df_cm, "mr_any_q2") > 0.5)) & (sim_e.gcol(df_cm, "mr_any_brk") < 0.5) & (sim_e.gcol(df_cm, "mr_max_b08_2d") >= 1.0)

    holds0 = {"S1": 15, "S2": 10, "S3": 10, "S4": 20, "ERBO": 4, "CM20": 3}
    sk_c2 = {"S1": None, "S2": None, "S3": "S3_DM_PureSafe4", "S4": "S4_DM_Poison"}
    sk_c2_l20 = {"S1": None, "S2": "S2_Lhasa20", "S3": "S3_DM_PureSafe4", "S4": "S4_DM_Poison"}
    sk_c2_l20dm = {"S1": None, "S2": "S2_L20_DM_Soft", "S3": "S3_DM_PureSafe4", "S4": "S4_DM_Poison"}
    sk_p1 = {"S1": None, "S2": None, "S3": None, "S4": None}

    p1 = r89.eval_isval_15cell_all4(hub, siphon, tags, dfs, specs, mu_map, sk_p1, holds0, {"mode": "FIXED"})
    pr_harv_only = r58.paired_exit_isolation(p1["res0"]["trades"], hub, siphon, slim_ctx, holds0, {"mode": "W5_T2_HARV_ONLY"})
    print(f"[Paired Exit W5_T2_HARV_ONLY] {pr_harv_only}")

    extra_tests = [
        ("C2_S3PS4_S4DM", sk_c2, 15, {"mode": "FIXED"}, None),
        ("C2b_S3PS4_S2L20_S4DM", sk_c2_l20, 15, {"mode": "FIXED"}, None),
        ("C2c_S3PS4_S2L20DM_S4DM", sk_c2_l20dm, 15, {"mode": "FIXED"}, None),
        ("C2d_C2_HarvOnly", sk_c2, 15, {"mode": "W5_T2_HARV_ONLY"}, None),
        ("C2e_C2_HarvSip36", sk_c2, 15, {"mode": "SELF_ONLY", "tail_on": False, "sip_on": True, "sip_scope": "HARV", "harv_min": 0.15, "sip_thr": 36.0}, None),
        ("C2f_C2L20_HarvSip36", sk_c2_l20, 15, {"mode": "SELF_ONLY", "tail_on": False, "sip_on": True, "sip_scope": "HARV", "harv_min": 0.15, "sip_thr": 36.0}, None),
        ("C2g_C2_CM845_BcnQ12_H2F5", sk_c2, 15, {"mode": "FIXED"}, ("CM20", "sc_w4b_cm20_h4_c5", 84.5, g_cm_bcn, 2, 5)),
        ("C2h_C2_EB910_Q12MA20_H3F5", sk_c2, 15, {"mode": "FIXED"}, ("ERBO", "sc_w4b_erbo_base", 91.0, g_eb_elite, 3, 5)),
        ("P1_HarvOnly", sk_p1, 15, {"mode": "W5_T2_HARV_ONLY"}, None),
    ]

    r9_out = {}
    for nm, sk, h1, ec, sw_cfg in extra_tests:
        h_u = {**holds0, "S1": h1}
        if sw_cfg is None:
            sq_u, af_u, idl_u, fl_u, th_u = None, ("S1", "S2", "S3", "S4"), (), 0, None
        else:
            f_sw, c_sw, t_sw, g_sw, h_sw, fl_u = sw_cfg
            sq_u = {f_sw: eng.build_causal_swing_queue(df_eb if f_sw == "ERBO" else df_cm, hub, f_sw, c_sw, t_sw - 2.0, "tie_thermo", g_sw, "OPEN", VAL_HI)}
            af_u, idl_u = ("S1", "S2", "S3", "S4", f_sw), (f_sw,)
            h_u[f_sw] = h_sw
            th_u = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0, "ERBO": 89.5, "CM20": 84.0}
            th_u[f_sw] = t_sw
        ev = r89.eval_isval_15cell_all4(hub, siphon, tags, dfs, specs, mu_map, sk, h_u, ec, slim_ctx=slim_ctx, base_thrs=th_u, swing_sigs=sq_u, active_fams=af_u, idle_fill_fams=idl_u, swing_min_flat_days=fl_u)
        r9_out[nm] = {k: v for k, v in ev.items() if k != "res0"}
        print(f"  {nm:26s} | IS={ev['is']:5.2f} VAL={ev['val']:5.2f} Comb={ev['comb']:6.2f} | 15c(ISm={ev['is_min15']:.2f} Vm={ev['val_min15']:.2f} Cm={ev['comb_min15']:5.2f} Cmd={ev['comb_med15']:5.2f}) | mdd={ev['mdd_iv']}% wr_mdd={ev['worst_mdd15']}%")

    (CACHE_DIR / "r9_extra_lock.json").write_text(json.dumps(r9_out, indent=2), encoding="utf-8")
    print(f"[R9 Lock Done] elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
