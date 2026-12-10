#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3d_critic_probes.py — Probe exact F037/F027/F031 diff mechanisms & F037 4to5 on S4.4."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _a3_common as ac  # noqa: E402
import _a3_builder as ab  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _fm_pit_audit as pa  # noqa: E402
import _w2a_s43_helper as sh2a  # noqa: E402
import _w4a_builder as wb  # noqa: E402
import run_wave5b_audit as w5  # noqa: E402
import step1_h7_s43_abn_filters as h7  # noqa: E402
import step1_lo_factor_ablation as s1  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
import step2_gate5_f020_f037 as g5  # noqa: E402


def main() -> None:
    d34 = pickle.load(open(ac.W2A_DIR / "_cache/w2a_3to4_data.pkl", "rb"))
    d45 = pickle.load(open(ac.W2A_DIR / "_cache/w2a_4to5_data.pkl", "rb"))
    d12 = pickle.load(open(ac.W2A_DIR / "_cache/w2a_1to2_data.pkl", "rb"))
    comp = wb.load_w4a_bundle()

    f37_pairs = {
        ("2022-06-20", "000017"), ("2022-07-22", "000890"), ("2022-10-19", "002808"), ("2023-11-29", "603536"),
        ("2025-06-18", "002490"), ("2025-06-19", "002017"), ("2025-06-20", "600110"), ("2025-06-25", "002846"),
        ("2025-08-21", "605303"), ("2025-08-25", "002190"),
    }
    f27_pairs = {("2022-09-19", "002104"), ("2024-06-11", "000859"), ("2024-06-13", "002055")}
    tp = f37_pairs | f27_pairs
    _, lus = ac.build_lu_all(["F037", "F027"], target_pairs=tp)

    df34 = d34["df_all"].copy()
    df34["sc44"] = df34["base_sc"] - df34["f_T17_to_out"]
    print("=== F037 3to4 EXACT TRADE MECHANISMS ===")
    for dt, c6 in sorted(f37_pairs):
        sub = df34[(df34["dt"].astype(str).str[:10] == dt) & (df34["c6"].astype(str).str.zfill(6) == c6)]
        hit = lus["F037"].get((dt, c6), {}).get("t1_no_inst_hi_px", -1.0)
        if sub.empty:
            print(f"  {dt} {c6}: NOT IN d34 hit={hit}")
        else:
            r = sub.iloc[0]
            print(f"  {dt} {c6} {r['name']:8s} sc43={r['base_sc']:.1f} sc44={r['sc44']:.1f} hit37={hit} can_buy={r['can_buy']} r80={r['net_ret_080']*100:+.2f}% exit={r['exit_dt']}")

    print("\n=== F037 3to4 JUNE 2025 ALL CANDIDATES (>=85) ===")
    m25 = df34[(df34["dt"].astype(str).str[:10] >= "2025-06-16") & (df34["dt"].astype(str).str[:10] <= "2025-06-27") & (df34["sc44"] >= 85.0)]
    for r in m25.sort_values(["dt", "sc44"], ascending=[True, False]).itertuples(index=False):
        print(f"  {r.dt} {r.c6} {r.name:8s} sc44={r.sc44:.1f} can_buy={r.can_buy} r80={r.net_ret_080*100:+.2f}% exit={r.exit_dt}")

    print("\n=== F027 1to2 EXACT JUNE 2024 & SEP 2022 CANDIDATES ===")
    hf, tf = d12["df_h"], d12["df_tf"]
    for dt, c6 in sorted(f27_pairs):
        sh = hf[(hf["d2_dt"].astype(str).str[:10] == dt) & (hf["c6"].astype(str).str.zfill(6) == c6)]
        st = tf[(tf["dt"].astype(str).str[:10] == dt) & (tf["c6"].astype(str).str.zfill(6) == c6)]
        hit = lus["F027"].get((dt, c6), {}).get("t1_dormant_dredge", -1.0)
        sc_h = float(sh["score_active"].iloc[0]) if not sh.empty else np.nan
        sc_t = float(st["sc_kpl"].iloc[0]) if not st.empty else np.nan
        print(f"  {dt} {c6}: hit27={hit} hf_sc={sc_h} tf_sc={sc_t}")
    for dt in ("2022-09-19", "2024-06-11", "2024-06-13"):
        sh = hf[hf["d2_dt"].astype(str).str[:10] == dt]
        st = tf[tf["dt"].astype(str).str[:10] == dt]
        print(f"  Date {dt} hf(>=-10)={[(r.c6, r.name, round(r.score_active,1)) for r in sh.sort_values('score_active', ascending=False).head(3).itertuples()]} | tf={[(r.c6, r.name, round(r.sc_kpl,1)) for r in st.sort_values('sc_kpl', ascending=False).head(3).itertuples()]}")

    # Check F037 4to5 on S4.4 (o45_h)
    raw_pit = pa.recompute_causal_sfc_tables()
    zdjk_fn = pa.make_strict_zdjk_checker(pa.load_zdjk_records())
    assets, cal_all = comp["assets"], raw_pit["cal_all"]
    prev_all = {cal_all[i]: cal_all[i - 1] for i in range(1, len(cal_all))}
    enr = pa.enrich_missing_pit_features([
        comp["pack"]["d30_9"], comp["pack"]["d80_9"], pd.DataFrame(comp["o34_d"][0]),
        pd.DataFrame(comp["o34_d"][1]), pd.DataFrame(comp["o45_h"][0]), pd.DataFrame(comp["o45_h"][1]),
    ], prev_all, raw_pit["ice_3d_max"])
    comp["pack"]["d30_9"], comp["pack"]["d80_9"] = enr[0], enr[1]
    comp["o34_d"] = (enr[2].to_dict("records"), enr[3].to_dict("records"))
    comp["o45_h"] = (enr[4].to_dict("records"), enr[5].to_dict("records"))
    tp45 = set(zip(d45["df_all"]["dt"].astype(str).str[:10], d45["df_all"]["c6"].astype(str).str.zfill(6)))
    _, lu37_45 = ac.build_lu_all(["F037"], target_pairs=tp45)
    df45 = d45["df_all"]
    hits_45 = np.array([lu37_45["F037"].get((str(d)[:10], str(c).zfill(6)), {}).get("t1_no_inst_hi_px", 0.0) >= 1.0 for d, c in zip(df45["dt"], df45["c6"])])
    o45_pairs = {(str(r["buy_date"])[:10], str(r["code6"]).zfill(6)) for r in comp["o45_h"][1]}
    print(f"\n=== F037 4to5 CHECK: d45 hits={int(hits_45.sum())}/{len(df45)}, o45_h total={len(o45_pairs)}, o45_h hits={sum(lu37_45['F037'].get(p, {}).get('t1_no_inst_hi_px', 0.0) >= 1.0 for p in o45_pairs)} ===")
    # Check Gate 5 impact if we apply F037 POS_+8/+12/+999 to S4.4 o45_h (using d45 threshold 90 or Clean Half Quant? Check d45 rows!)
    from _s7b_common import S42_BUNDLE_PKL
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    cal_h = [d for d in cal_all if "2021-11-16" <= d <= "2024-12-31"]
    cal_l = [d for d in assets["cal_full"] if "2025-02-13" <= d <= "2026-12-03"]
    b_h30, pm_h, sp_h = w5._build_2124_df(comp, wb.cfg_full(s6_u5_abn12_p14=False, s7_u6_5ban_lt22t=False), "030", "2021-11-16")
    b_h80, _, _ = w5._build_2124_df(comp, wb.cfg_full(s6_u5_abn12_p14=False, s7_u6_5ban_lt22t=False), "080", "2021-11-16")
    b_l30, pm_l, sp_l = wb.build_step_dfs(comp, wb.cfg_full(s6_u5_abn12_p14=False), "TrackB_Tier0_SZ", "030")
    b_l80, _, _ = wb.build_step_dfs(comp, wb.cfg_full(s6_u5_abn12_p14=False), "TrackB_Tier0_SZ", "080")
    rb_h80 = fe.run_daybyday_forward_mirror(assets, b_h80, s2b.make_custom_rank_key(pm_h, "s4_default", sp_h), cal_h, prev_all, raw_pit["hs300_map"], "080", ice_3d_map=raw_pit["ice_3d_max"])
    rb_l80 = fe.run_daybyday_forward_mirror(assets, b_l80, s2b.make_custom_rank_key(pm_l, "s4_default", sp_l), cal_l, prev_all, raw_pit["hs300_map"], "080", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=raw_pit["mkt_amt_t"], ice_3d_map=raw_pit["ice_3d_max"])
    for w in (8.0, 12.0):
        sc45 = df45["base_sc"].to_numpy(float) + np.where(hits_45, w, 0.0)
        # Apply CLEAN_HALF_QUANT (same logic as sh2a.get_4to5_s43_rows): filter df45 by half_quant? Check!
        ev45 = s1.eval_4to5_variant(d45, s42, sc45, 90.0, True)
        pk45 = ev45["_picked"]
        print(f"  d45 POS_+{int(w)} standalone (ALL, NOT CLEAN_HALF_QUANT): 21_24={ev45['Y21_24']['nav80x']:.2f}x 25={ev45['Y2025']['nav80x']:.2f}x 26={ev45['OOS_2026']['nav80x']:.2f}x (n_pk={len(pk45)})")


if __name__ == "__main__":
    main()
