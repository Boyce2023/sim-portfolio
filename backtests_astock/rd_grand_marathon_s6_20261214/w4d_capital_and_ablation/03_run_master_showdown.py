#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""03_run_master_showdown.py — Unified 8-Arch Showdown across S5_Base, S5_T9a_L2M30, S5_T9b_L2M30 + Splits + 2-Slot."""
from __future__ import annotations

import importlib, os, pickle, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
RD_V3 = SIM / "backtests_astock/rd_subacct_v3_opt_20261214"
for _p in (CUR, SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track4_v3_critic", SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _w3_joint_eval import load_track1_fast_ctx  # noqa: E402
from _t2_yield_data import load_universal_stk_map  # noqa: E402
from s5_tier2_uncond_yield_engine import prepare_tier2_candidates  # noqa: E402
from run_stage2_full_showdown import _norm_tr  # noqa: E402
from _w4d_eval_engine import compute_perf_stats, run_unified_forward_mirror, strip_luck_vs_base  # noqa: E402

m01 = importlib.import_module("01_run_baseline_showdown")
FEES = (80.0, 120.0, 150.0, 200.0)


def main() -> None:
    t0 = time.time()
    ctx = load_track1_fast_ctx()
    cache, base = ctx["cache"], ctx["base"]
    rp, prev_all = base["raw_pit"], base["prev_all"]
    cal_h, cal_l = cache["cal_h"], cache["cal_l"]
    v2_base, v3_base = cache["v2_p13"], cache["v3_clean"]

    plus_cache = pickle.load(open(CUR / "w4d_s5_plus_cache.pkl", "rb"))
    v2_pa, v3_pa = plus_cache["v2_plus_a"], plus_cache["v3_plus_a"]
    v2_pb, v3_pb = plus_cache["v2_plus_b"], plus_cache["v3_plus_b"]
    bc_old = pickle.load(open(CUR / "w4d_baseline_cache.pkl", "rb"))
    sub_cache = bc_old["sub_cache"]

    abn = _norm_tr(RD_V3 / "track2_abn_m5b/abn_combo/opt_trades.parquet")
    y5 = _norm_tr(RD_V3 / "track1_y4a_y5/y5/opt_trades.parquet")
    stk_map = load_universal_stk_map(set(abn["code6"]) | set(y5["code6"]), min_date="2021-01-01")
    t2_abn = prepare_tier2_candidates(abn, "Abn_1s", prev_all, rp["mkt_amt_t"], rp["ice_3d_max"], min_amt_t=1.3, sub_prio=0.0)
    t2_dual = pd.concat([t2_abn, prepare_tier2_candidates(y5, "Y5_2s", prev_all, rp["mkt_amt_t"], rp["ice_3d_max"], min_amt_t=1.3, sub_prio=0.1)], ignore_index=True)

    r2_b120 = run_unified_forward_mirror(base["assets"], v2_base, None, stk_map, ctx["rk_h"], cal_h, prev_all, rp["hs300_map"], fee_bps=120.0, yield_mode="no_yield", n_slots=1)
    r3_b120 = run_unified_forward_mirror(base["assets"], v3_base, None, stk_map, ctx["rk_l"], cal_l, prev_all, rp["hs300_map"], fee_bps=120.0, yield_mode="no_yield", n_slots=1, zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, mkt_amt_map=rp["mkt_amt_t"])
    p1a_base120 = compute_perf_stats(r2_b120["cal"], r2_b120["dr"], r2_b120["c300"], "2021-11-16", "2024-09-23")["nav"]

    arch_specs = [
        ("Arch0_S5_Base", "现役S5.0纯单仓", v2_base, v3_base, None, "no_yield", 1),
        ("Arch1a_S5_T9a_L2M30", "S5.0+T9a(13F)+L2_M30", v2_pa, v3_pa, None, "no_yield", 1),
        ("Arch1b_S5_T9b_L2M30", "S5.0+T9b(14F)+L2_M30", v2_pb, v3_pb, None, "no_yield", 1),
        ("Arch2a_Base_Gold_pA", "S5_Base+控异动V3(>=1.3T,plan_A)", v2_base, v3_base, t2_abn, "plan_A", 1),
        ("Arch2a_Base_Gold_pB", "S5_Base+控异动V3(>=1.3T,plan_B)", v2_base, v3_base, t2_abn, "plan_B", 1),
        ("Arch2b_T9a_Gold_pA_BestW4", "BestW4首选:T9a+L2M30+控异动V3(plan_A)", v2_pa, v3_pa, t2_abn, "plan_A", 1),
        ("Arch2b_T9a_Gold_pB", "T9a+L2M30+控异动V3(plan_B)", v2_pa, v3_pa, t2_abn, "plan_B", 1),
        ("Arch2c_T9b_Gold_pA", "T9b+L2M30+控异动V3(plan_A,含澳弘交互)", v2_pb, v3_pb, t2_abn, "plan_A", 1),
        ("Arch2c_T9b_Gold_pB", "T9b+L2M30+控异动V3(plan_B)", v2_pb, v3_pb, t2_abn, "plan_B", 1),
        ("Arch3a_Base_Dual_pA", "S5_Base+控异动+Y5(>=1.3T,plan_A)", v2_base, v3_base, t2_dual, "plan_A", 1),
        ("Arch3a_Base_Dual_pB", "S5_Base+控异动+Y5(>=1.3T,plan_B)", v2_base, v3_base, t2_dual, "plan_B", 1),
        ("Arch3b_T9a_Dual_pA_BestW4", "BestW4双核:T9a+L2M30+控异动+Y5(plan_A)", v2_pa, v3_pa, t2_dual, "plan_A", 1),
        ("Arch3b_T9a_Dual_pB", "T9a+L2M30+控异动+Y5(plan_B)", v2_pa, v3_pa, t2_dual, "plan_B", 1),
        ("Arch3c_T9b_Dual_pA", "T9b+L2M30+控异动+Y5(plan_A)", v2_pb, v3_pb, t2_dual, "plan_A", 1),
        ("Arch3c_T9b_Dual_pB", "T9b+L2M30+控异动+Y5(plan_B)", v2_pb, v3_pb, t2_dual, "plan_B", 1),
        ("Arch7a_Pure_2Slot_Base", "2槽半仓滚复利(S5_Base)", v2_base, v3_base, None, "no_yield", 2),
        ("Arch7b_Pure_2Slot_T9a", "2槽半仓滚复利(T9a+L2M30)", v2_pa, v3_pa, None, "no_yield", 2),
        ("Arch7c_Pure_2Slot_T9b", "2槽半仓滚复利(T9b+L2M30)", v2_pb, v3_pb, None, "no_yield", 2),
        ("Arch7d_Pure_2Slot_T9a_Gold_pA", "2槽半仓滚复利(T9a_Gold_pA)", v2_pa, v3_pa, t2_abn, "plan_A", 2),
    ]

    rows, stored = [], {}
    for aid, note, v2_d, v3_d, t2_d, ym, nsl in arch_specs:
        ta = time.time()
        dr2_f, dr3_f = {}, {}
        res2_120 = res3_120 = None
        for fb in FEES:
            r2 = run_unified_forward_mirror(base["assets"], v2_d, t2_d, stk_map, ctx["rk_h"], cal_h, prev_all, rp["hs300_map"], fee_bps=fb, yield_mode=ym, n_slots=nsl)
            r3 = run_unified_forward_mirror(base["assets"], v3_d, t2_d, stk_map, ctx["rk_l"], cal_l, prev_all, rp["hs300_map"], fee_bps=fb, yield_mode=ym, n_slots=nsl, zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, mkt_amt_map=rp["mkt_amt_t"])
            dr2_f[int(fb)], dr3_f[int(fb)] = r2["dr"], r3["dr"]
            if int(fb) == 120:
                res2_120, res3_120 = r2, r3
        st2 = strip_luck_vs_base(base["assets"], v2_base, r2_b120["tdf"], v2_d, t2_d, res2_120, stk_map, ctx["rk_h"], cal_h, prev_all, rp["hs300_map"], 120.0, ym, nsl)
        st3 = strip_luck_vs_base(base["assets"], v3_base, r3_b120["tdf"], v3_d, t2_d, res3_120, stk_map, ctx["rk_l"], cal_l, prev_all, rp["hs300_map"], 120.0, ym, nsl, zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, mkt_amt_map=rp["mkt_amt_t"])
        mc_dr2, mc_dr3, mc_m2, mc_m3, mc_5y = [], [], [], [], []
        for s in range(200):
            m2r = run_unified_forward_mirror(base["assets"], v2_d, t2_d, stk_map, ctx["rk_h"], cal_h, prev_all, rp["hs300_map"], fee_bps=150.0, yield_mode=ym, n_slots=nsl, rand_seed=s)["dr"]
            m3r = run_unified_forward_mirror(base["assets"], v3_d, t2_d, stk_map, ctx["rk_l"], cal_l, prev_all, rp["hs300_map"], fee_bps=150.0, yield_mode=ym, n_slots=nsl, rand_seed=s, zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, mkt_amt_map=rp["mkt_amt_t"])["dr"]
            mc_dr2.append(m2r); mc_dr3.append(m3r)
            mc_m2.append(float(np.prod(1.0 + m2r))); mc_m3.append(float(np.prod(1.0 + m3r)))
            mc_5y.append(mc_m2[-1] * mc_m3[-1])
        tdf2, tdf3 = res2_120["tdf"], res3_120["tdf"]
        nt2_2 = int(tdf2["is_tier2"].fillna(False).sum()) if not tdf2.empty else 0
        nt2_3 = int(tdf3["is_tier2"].fillna(False).sum()) if not tdf3.empty else 0
        row = m01._pack_arch_row(aid, note, res2_120["cal"], res2_120["c300"], dr2_f, res3_120["cal"], res3_120["c300"], dr3_f, p1a_base120, st2, st3, mc_m2, mc_m3, mc_5y, nt2_2, nt2_3, st3["drop_n"], len(res3_120["blocked_events"]), len(tdf2), len(tdf3))
        rows.append(row)
        stored[aid] = {"dr2": dr2_f, "dr3": dr3_f, "st2": st2, "st3": st3, "mc_dr2": mc_dr2, "mc_dr3": mc_dr3, "tdf2": tdf2, "tdf3": tdf3, "res2": res2_120, "res3": res3_120}
        print(f"[{aid:30s}] M2={row['M2_120x']:8.1f}x M3={row['M3_120x']:9.1f}x MDD={row['M3_mdd120%']:6.2f}% stC={row['M3_stripCasc_120x']:9.1f}x ex1={row['M3_stripAdd1_120x']:9.1f}x ({time.time()-ta:.1f}s)", flush=True)

    cal2, c3_2 = r2_b120["cal"], r2_b120["c300"]
    cal3, c3_3 = r3_b120["cal"], r3_b120["c300"]
    split_specs = [
        ("Arch5a_Split_90_10_T9a_Gold_pA", "90%BestW4_T9a_Gold_pA + 10%Sub4", "Arch2b_T9a_Gold_pA_BestW4", 0.90, "Sub4_Opt"),
        ("Arch5b_Split_90_10_T9a_Dual_pA", "90%BestW4_T9a_Dual_pA + 10%Sub4", "Arch3b_T9a_Dual_pA_BestW4", 0.90, "Sub4_Opt"),
        ("Arch5c_Split_90_10_T9b_Gold_pA", "90%T9b_Gold_pA + 10%Sub4", "Arch2c_T9b_Gold_pA", 0.90, "Sub4_Opt"),
        ("Arch5d_Split_90_10_T9b_Dual_pA", "90%T9b_Dual_pA + 10%Sub4", "Arch3c_T9b_Dual_pA", 0.90, "Sub4_Opt"),
        ("Arch5e_Split_90_10_T9a_Gold_Sub5", "90%BestW4_T9a_Gold_pA + 10%Sub5(+Y5)", "Arch2b_T9a_Gold_pA_BestW4", 0.90, "Sub5_Opt"),
        ("Arch6a_Split_85_15_T9a_Gold_pA", "85%BestW4_T9a_Gold_pA + 15%Sub4", "Arch2b_T9a_Gold_pA_BestW4", 0.85, "Sub4_Opt"),
        ("Arch6b_Split_85_15_T9a_Dual_pA", "85%BestW4_T9a_Dual_pA + 15%Sub4", "Arch3b_T9a_Dual_pA_BestW4", 0.85, "Sub4_Opt"),
        ("Arch6c_Split_85_15_T9b_Gold_pA", "85%T9b_Gold_pA + 15%Sub4", "Arch2c_T9b_Gold_pA", 0.85, "Sub4_Opt"),
        ("Arch6d_Split_85_15_T9b_Dual_pA", "85%T9b_Dual_pA + 15%Sub4", "Arch3c_T9b_Dual_pA", 0.85, "Sub4_Opt"),
    ]
    unreb_notes = []
    for sid, note, main_k, w_m, sub_k in split_specs:
        w_s = 1.0 - w_m
        m_obj, s_obj = stored[main_k], sub_cache[sub_k]
        dr2_f = {int(f): w_m * m_obj["dr2"][int(f)] + w_s * s_obj["dr2"][int(f)] for f in FEES}
        dr3_f = {int(f): w_m * m_obj["dr3"][int(f)] + w_s * s_obj["dr3"][int(f)] for f in FEES}
        unreb_notes.append({"arch_id": sid, "daily_rebal_M3_120x": round(float(np.prod(1.0 + dr3_f[120])), 2), "no_rebal_M3_120x": round(w_m * float(np.prod(1.0 + m_obj["dr3"][120])) + w_s * float(np.prod(1.0 + s_obj["dr3"][120])), 2)})
        def _cs(st_m, d_sub, c_a, c3_a, lo, hi):
            return {
                "stripCasc_120x": compute_perf_stats(c_a, w_m * st_m["stripCasc_dr"] + w_s * d_sub, c3_a, lo, hi)["nav"],
                "stripAddTop1_120x": compute_perf_stats(c_a, w_m * st_m["stripAddTop1_dr"] + w_s * d_sub, c3_a, lo, hi)["nav"],
                "stripAddTop3_120x": compute_perf_stats(c_a, w_m * st_m["stripAddTop3_dr"] + w_s * d_sub, c3_a, lo, hi)["nav"],
                "port_exTop1_120x": compute_perf_stats(c_a, w_m * st_m["port_exTop1_dr"] + w_s * d_sub, c3_a, lo, hi)["nav"],
                "port_exTop3_120x": compute_perf_stats(c_a, w_m * st_m["port_exTop3_dr"] + w_s * d_sub, c3_a, lo, hi)["nav"],
                "casc_n": st_m["casc_n"],
            }
        mc_m2 = [float(np.prod(1.0 + w_m * m_obj["mc_dr2"][s] + w_s * s_obj["mc2"][s])) for s in range(200)]
        mc_m3 = [float(np.prod(1.0 + w_m * m_obj["mc_dr3"][s] + w_s * s_obj["mc3"][s])) for s in range(200)]
        rows.append(m01._pack_arch_row(sid, note, cal2, c3_2, dr2_f, cal3, c3_3, dr3_f, p1a_base120, _cs(m_obj["st2"], s_obj["dr2"][120], cal2, c3_2, "2021-11-16", "2024-12-31"), _cs(m_obj["st3"], s_obj["dr3"][120], cal3, c3_3, "2025-02-13", str(cal3[-1])), mc_m2, mc_m3, [mc_m2[i]*mc_m3[i] for i in range(200)]))

    s4_o = sub_cache["Sub4_Opt"]
    mc2_s4, mc3_s4 = [float(np.prod(1.0 + x)) for x in s4_o["mc2"]], [float(np.prod(1.0 + x)) for x in s4_o["mc3"]]
    rows.append(m01._pack_arch_row("Ref_Sub4_Only_100pct", "纯2号副仓4腿对照(同日历)", cal2, c3_2, s4_o["dr2"], cal3, c3_3, s4_o["dr3"], p1a_base120, {"stripCasc_120x": compute_perf_stats(cal2, s4_o["dr2"][120], c3_2, "2021-11-16", "2024-12-31")["nav"], "stripAddTop1_120x": np.nan, "stripAddTop3_120x": np.nan, "port_exTop1_120x": np.nan, "port_exTop3_120x": np.nan, "casc_n": 0}, {"stripCasc_120x": compute_perf_stats(cal3, s4_o["dr3"][120], c3_3, "2025-02-13", str(cal3[-1]))["nav"], "stripAddTop1_120x": np.nan, "stripAddTop3_120x": np.nan, "port_exTop1_120x": np.nan, "port_exTop3_120x": np.nan, "casc_n": 0}, mc2_s4, mc3_s4, [mc2_s4[i]*mc3_s4[i] for i in range(200)]))

    pd.DataFrame(rows).to_csv(CUR / "w4d_arch_showdown_matrix.csv", index=False)
    with open(CUR / "w4d_master_cache.pkl", "wb") as f:
        pickle.dump({"stored": stored, "sub_cache": sub_cache, "unreb_notes": unreb_notes}, f)
    print(f"\n[MASTER SHOWDOWN DONE in {time.time()-t0:.1f}s] -> {len(rows)} rows written.")


if __name__ == "__main__":
    main()
