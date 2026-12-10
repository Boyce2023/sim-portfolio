#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
from __future__ import annotations
import json, os, pickle, sys
from pathlib import Path
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np, pandas as pd

CUR = Path(__file__).resolve().parent
sys.path.insert(0, str(CUR))
import _a3_common as ac, _w4a_builder as wb, _fm_pit_audit as pa, _fm_daybyday_engine as fe, run_wave5b_audit as w5
import step2b_9strat_swap_sim as s2b, step1_lo_factor_ablation as s1, step3_q32_l2_abear_and_b2_agri as q32
from _s7b_common import S42_BUNDLE_PKL, TRIB_PKL

comp = wb.load_w4a_bundle()
raw_pit = pa.recompute_causal_sfc_tables()
cal_all = raw_pit["cal_all"]
prev_all = {cal_all[i]: cal_all[i - 1] for i in range(1, len(cal_all))}
enr = pa.enrich_missing_pit_features([
    comp["pack"]["d30_9"], comp["pack"]["d80_9"], pd.DataFrame(comp["o34_d"][0]),
    pd.DataFrame(comp["o34_d"][1]), pd.DataFrame(comp["o45_h"][0]), pd.DataFrame(comp["o45_h"][1]),
], prev_all, raw_pit["ice_3d_max"])
comp["pack"]["d30_9"], comp["pack"]["d80_9"] = enr[0], enr[1]
comp["o34_d"] = (enr[2].to_dict("records"), enr[3].to_dict("records"))
comp["o45_h"] = (enr[4].to_dict("records"), enr[5].to_dict("records"))

# 1. Check baseline M2 & M3 ledgers for F025/F029/F034/F031/F020/F027/F036/F037 hits
cal_h = [d for d in cal_all if "2021-11-16" <= d <= "2024-12-31"]
cal_l = [d for d in comp["assets"]["cal_full"] if "2025-02-13" <= d <= "2026-12-03"]
b_h80, pm_h, sp_h = w5._build_2124_df(comp, wb.cfg_full(s6_u5_abn12_p14=False, s7_u6_5ban_lt22t=False), "080", "2021-11-16")
b_l80, pm_l, sp_l = wb.build_step_dfs(comp, wb.cfg_full(s6_u5_abn12_p14=False), "TrackB_Tier0_SZ", "080")
zdjk_fn = pa.make_strict_zdjk_checker(pa.load_zdjk_records())
rb_h = fe.run_daybyday_forward_mirror(comp["assets"], b_h80, s2b.make_custom_rank_key(pm_h, "s4_default", sp_h), cal_h, prev_all, raw_pit["hs300_map"], "080", ice_3d_map=raw_pit["ice_3d_max"])
rb_l = fe.run_daybyday_forward_mirror(comp["assets"], b_l80, s2b.make_custom_rank_key(pm_l, "s4_default", sp_l), cal_l, prev_all, raw_pit["hs300_map"], "080", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=raw_pit["mkt_amt_t"], ice_3d_map=raw_pit["ice_3d_max"])
print(f"BASE M2 n={len(rb_h['tdf'])} nav={np.prod(1+rb_h['dr']):.2f} | M3 n={len(rb_l['tdf'])} nav={np.prod(1+rb_l['dr']):.2f}")

tdf_all = pd.concat([rb_h["tdf"].assign(ep="M2"), rb_l["tdf"].assign(ep="M3")], ignore_index=True)
tp = set(zip(tdf_all["buy_date"].astype(str), tdf_all["code6"].astype(str))) | set(zip(b_h80["buy_date"].astype(str), b_h80["code6"].astype(str))) | set(zip(b_l80["buy_date"].astype(str), b_l80["code6"].astype(str)))
_, lus = ac.build_lu_all(list(ac.PLUGINS.keys()), target_pairs=tp)

checks = [
    ("F020", "mkt_ldr_fail_t1", "s_20cm_l1_lowopen"),
    ("F025", "rebound_1b_gap4", "s_20cm_l2_inst"),
    ("F027", "t1_dormant_dredge", "s_1to2"),
    ("F029", "t2_ho_dump_before_zt", "s_20cm_l4_v11"),
    ("F029", "t2_ho_dump_before_zt", "s_20cm_l2_inst"),
    ("F031", "t1_mem_gene4", "s_20cm_l4_v11"),
    ("F034", "t1_yizi_leak_vol", "s_20cm_l2_inst"),
    ("F036", "t1_yizi_hot15", "s_2to3"),
    ("F037", "t1_no_inst_hi_px", "s_3to4"),
]
for fid, fkey, sid in checks:
    sub = tdf_all[tdf_all["sid"] == sid]
    hits = [r for r in sub.itertuples() if lus[fid].get((r.buy_date, r.code6), {}).get(fkey, 0.0) >= 1.0]
    print(f"{fid} on TAKEN {sid}: n_hits={len(hits)}")
    for r in hits:
        print(f"  {r.ep} {r.buy_date} {r.code6} {r.name} sc={r.score:.2f} ret80={r.net_ret*100:+.2f}%")

# Also check pre_c2_lu vs w3 c2_yield_pen rows
w3 = comp["w3a"]["modes"]["kpl_zsxq_fixed"]["d80"]
w3_l2_c2 = w3[(w3["sid"] == "s_20cm_l2_inst") & (w3["c2_yield_pen"] < 0)]
print("w3_l2 c2<0 total:", len(w3_l2_c2), "in pre_c2_lu:", sum((r.buy_date, r.code6) in comp["pre_c2_lu"] for r in w3_l2_c2.itertuples()))
