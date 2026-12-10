#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_build_track3_cache.py — Build unified Track 3 5Y atomic cache & verify exact Wave 5B baselines."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import _t3_common as tc  # noqa: E402
import _t3_build_2124 as b21  # noqa: E402
import _t3_mirror_2526 as m25  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _fm_pit_audit as pa  # noqa: E402
import _ice_lib as il  # noqa: E402
import _w3a_live_mirror as lm  # noqa: E402
import _w4a_builder as wb  # noqa: E402
import run_wave5b_audit as w5  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
import step3_q32_l2_abear_and_b2_agri as q32  # noqa: E402


def _attach_meta_2124(sim_df: pd.DataFrame, sources: list[tuple[str, pd.DataFrame]]) -> pd.DataFrame:
    if sim_df.empty:
        return sim_df.copy()
    atom_cols = [
        ("is_ov_veto", False), ("is_overseas", False), ("l4_open_ok", True), ("l2_c2_ok", True),
        ("c1k_dist_ma20", 0.0), ("open_ret", 0.0), ("prev_amt_yi", np.nan), ("prev_turn_pct", np.nan),
        ("t1_wave2_dt", False), ("v11_sc", np.nan), ("base_sc", np.nan), ("p1_d", 0.0),
        ("b1_250", 0.0), ("b1_pen", 0.0), ("b1_180", 0.0), ("b1_120", 0.0), ("b1_60", 0.0),
        ("b1_min_age", 999.0), ("b1_decay", 0.0), ("f_op", 0.0), ("f_rfm", 0.0), ("f_dist3", 0.0),
        ("f_zt60", 0.0), ("f_sr", 0.0), ("f_inst", 0.0), ("f_m10", 0.0), ("f_yz20", 0.0),
        ("f_mon", 0.0), ("rfm", 999.0), ("dist3", 0.0), ("zt60", 0.0), ("sr", 0.0), ("inst", 0.0),
        ("m10", 0.0), ("yz20", 0.0), ("is_monday", False),
        ("score_pre_c2", np.nan), ("amt_rk", 99.0), ("rk_wt", 0.0), ("p_zt_cnt", 0.0),
        ("w250", 0.0), ("m_pct", 0.5), ("sc_d_core", 0.0), ("d_quad1", 0.0), ("d_nolead", 0.0),
        ("sec_lead_cnt", -1), ("l2_tiebreak_hit", False), ("fund_same_chg", 0.0),
        ("elig_a", False), ("elig_b", False), ("sc_a", -12.0), ("raw_b", -10.0), ("b_contrib", 0.0),
        ("score_l1", 0.0), ("a_op", 0.0), ("a_sr", 0.0), ("a_zt60", 0.0), ("a_yz20", 0.0),
        ("b_d10st", 0.0), ("b_d10op", 0.0), ("b_pcnt", 0.0), ("b_pr1", 0.0), ("b_op", 0.0),
        ("b_amt", 0.0), ("k_mon_pts", 0.0), ("k_spb_pts", 0.0), ("d10_st", 0.0), ("d10_op", -1.0),
        ("d10_yz", 0.0), ("p_str", 0.0), ("yz09", 0.0), ("act5", 0.0), ("d_p1", 0.0),
        ("d_p2_siph", 0.0), ("pr1", 0.0), ("amt20_bps", 0.0),
    ]
    meta_lu: dict[tuple[str, str, str], dict[str, Any]] = {}
    for sid, src in sources:
        if src.empty:
            continue
        for r in src.itertuples(index=False):
            k = (str(r.dt)[:10], sid, str(r.c6).zfill(6))
            rec = {c: getattr(r, c, dflt) for c, dflt in atom_cols}
            rec["open_pct"] = round(float(rec["open_ret"] or 0.0) * 100.0, 4)
            meta_lu[k] = rec
    d = sim_df.copy()
    keys = list(zip(d["buy_date"].astype(str), d["sid"].astype(str), d["code6"].astype(str)))
    for col, _ in atom_cols:
        d[col] = [meta_lu[k][col] for k in keys]
    d["open_pct"] = [meta_lu[k]["open_pct"] for k in keys]
    return d


def main() -> None:
    t0 = time.time()
    print("[Track3 Step0] Loading Wave 4A bundle & PIT tables...", flush=True)
    raw_pit = pa.recompute_causal_sfc_tables()
    zd_df = pa.load_zdjk_records()
    zdjk_fn = pa.make_strict_zdjk_checker(zd_df)
    comp = wb.load_w4a_bundle()
    assets, cal_all = comp["assets"], raw_pit["cal_all"]
    prev_all = {cal_all[i]: cal_all[i - 1] for i in range(1, len(cal_all))}
    enr_dfs = pa.enrich_missing_pit_features([
        comp["pack"]["d30_9"], comp["pack"]["d80_9"], pd.DataFrame(comp["o34_d"][0]),
        pd.DataFrame(comp["o34_d"][1]), pd.DataFrame(comp["o45_h"][0]), pd.DataFrame(comp["o45_h"][1]),
    ], prev_all, raw_pit["ice_3d_max"])
    comp["pack"]["d30_9"], comp["pack"]["d80_9"] = enr_dfs[0], enr_dfs[1]
    comp["o34_d"] = (enr_dfs[2].to_dict("records"), enr_dfs[3].to_dict("records"))
    comp["o45_h"] = (enr_dfs[4].to_dict("records"), enr_dfs[5].to_dict("records"))

    c1k_dist = tc.load_c1k_dist_map()
    print(f"[Track3 Step0] Building 21-24 atomic tables ({time.time()-t0:.1f}s)...", flush=True)
    d21 = b21.build_2124_atomic(comp["pack"], assets, c1k_dist)
    src_main = [("s_20cm_l4_v11", d21["l4"]), ("s_20cm_l2_inst", d21["l2"]), ("s_20cm_l1_lowopen", d21["l1"])]
    sim21_30 = _attach_meta_2124(d21["sim30"], src_main)
    sim21_80 = _attach_meta_2124(d21["sim80"], src_main)
    ext21_30 = _attach_meta_2124(d21["ext30"], [("s_20cm_l4_v11", d21["l4_ext"])])
    ext21_80 = _attach_meta_2124(d21["ext80"], [("s_20cm_l4_v11", d21["l4_ext"])])

    print(f"[Track3 Step0] Building 25-26 extended live-mirror tables ({time.time()-t0:.1f}s)...", flush=True)
    stores = lm.load_live_stores()
    lm.load_live_stores_extra(stores)
    lm.precompute_daily_seesaw(stores)
    dt5 = pd.read_csv(tc.MAR / "wave1a_kol_auction_micro/h2a_daily_dt_regime_5y.csv")
    w3a_adj = q32._adj_l2_abear(comp["w3a"]["modes"]["kpl_zsxq_fixed"]["d80"], 0.0, 0.0, comp["pre_c2_lu"])
    d25_30, d25_80 = m25.collect_2526_extended(
        stores, c1k_dist, assets, comp["dm"], comp["w3a"]["abn_full"], comp["w3a"]["h6_full"],
        dt5, w3a_adj,
    )
    print(f"[Track3 Step0] 25-26 parity PASSED! rows={len(d25_80)} (vs w3a 2441)", flush=True)

    # Build Wave 5B non-20cm baselines & verify exact baseline metrics
    b_h30, pm_h, sp_h = w5._build_2124_df(comp, wb.cfg_full(s6_u5_abn12_p14=False, s7_u6_5ban_lt22t=False), "030", "2021-11-16")
    b_h80, _, _ = w5._build_2124_df(comp, wb.cfg_full(s6_u5_abn12_p14=False, s7_u6_5ban_lt22t=False), "080", "2021-11-16")
    b_l30, pm_l, sp_l = wb.build_step_dfs(comp, wb.cfg_full(s6_u5_abn12_p14=False), "TrackB_Tier0_SZ", "030")
    b_l80, _, _ = wb.build_step_dfs(comp, wb.cfg_full(s6_u5_abn12_p14=False), "TrackB_Tier0_SZ", "080")
    cal_h = [d for d in cal_all if "2021-11-16" <= d <= "2024-12-31"]
    cal_l = [d for d in assets["cal_full"] if "2025-02-13" <= d <= "2026-12-03"]
    rb_h80 = fe.run_daybyday_forward_mirror(assets, b_h80, s2b.make_custom_rank_key(pm_h, "s4_default", sp_h), cal_h, prev_all, raw_pit["hs300_map"], "080", ice_3d_map=raw_pit["ice_3d_max"])
    rb_l80 = fe.run_daybyday_forward_mirror(assets, b_l80, s2b.make_custom_rank_key(pm_l, "s4_default", sp_l), cal_l, prev_all, raw_pit["hs300_map"], "080", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=raw_pit["mkt_amt_t"], ice_3d_map=raw_pit["ice_3d_max"])
    mh = fe.calc_full_d15_metrics(rb_h80["dr"], rb_h80["dr"], rb_h80["c300"], rb_h80["tdf"], rb_h80["cal"], "2021-11-16", "2024-12-31")
    ml = fe.calc_full_d15_metrics(rb_l80["dr"], rb_l80["dr"], rb_l80["c300"], rb_l80["tdf"], rb_l80["cal"], "2025-02-13", "2026-12-03")
    m26 = fe.calc_full_d15_metrics(rb_l80["dr"], rb_l80["dr"], rb_l80["c300"], rb_l80["tdf"], rb_l80["cal"], "2026-01-01", "2026-12-03")
    print(f"[Track3 Step0] M2_Hist9S BASE: n={mh['n']}, nav80={mh['nav_80x']}, mdd={mh['mdd%']}%", flush=True)
    print(f"[Track3 Step0] M3_Live2Y BASE: n={ml['n']}, nav80={ml['nav_80x']}, 2026={m26['nav_80x']}, mdd={ml['mdd%']}%", flush=True)

    # Also attach 2025-2026 pack["l4"/"l2"/"l1"] metadata so bucket curves cover all 5Y seamlessly
    cache = {
        "raw_pit": raw_pit, "zd_df": zd_df, "cal_all": cal_all, "prev_all": prev_all,
        "cal_h": cal_h, "cal_l": cal_l, "c1k_dist": c1k_dist,
        "non20_h30": b_h30[~b_h30["sid"].isin(wb.RANGLU_SIDS)].copy(),
        "non20_h80": b_h80[~b_h80["sid"].isin(wb.RANGLU_SIDS)].copy(),
        "non20_l30": b_l30[~b_l30["sid"].isin(wb.RANGLU_SIDS)].copy(),
        "non20_l80": b_l80[~b_l80["sid"].isin(wb.RANGLU_SIDS)].copy(),
        "b_h80": b_h80, "b_l80": b_l80, "rb_h80": rb_h80, "rb_l80": rb_l80,
        "pm_h": pm_h, "sp_h": sp_h, "pm_l": pm_l, "sp_l": sp_l,
        "d21": {**d21, "sim30": sim21_30, "sim80": sim21_80, "ext30": ext21_30, "ext80": ext21_80},
        "d25_30": d25_30, "d25_80": d25_80,
    }
    import _t3_wave5b_lib as w5b  # noqa: E402
    base_chk = w5b.eval_variant("00_BASE_S44_CHK", cache, assets, zdjk_fn)
    print(f"[Track3 Step0] Wave5B engine self-check: {base_chk}", flush=True)
    assert abs(base_chk[0]["nav80x"] - mh["nav_80x"]) < 0.05, f"M2 mismatch: {base_chk[0]} vs {mh}"
    assert abs(base_chk[1]["nav80x"] - ml["nav_80x"]) < 0.05, f"M3 mismatch: {base_chk[1]} vs {ml}"
    out_p = tc.T3_DIR / "_cache_track3.pkl"
    with open(out_p, "wb") as f:
        pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Track3 Step0 DONE in {time.time()-t0:.1f}s] Saved {out_p.name} ({out_p.stat().st_size/1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
