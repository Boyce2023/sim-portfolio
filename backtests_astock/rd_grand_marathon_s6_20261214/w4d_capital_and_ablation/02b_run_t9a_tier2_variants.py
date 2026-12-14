#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""02b_run_t9a_tier2_variants.py — Run T9a(13F)+L2_M30 Tier-2 & Split variants (cleanest zero-drop S5_Plus)."""
from __future__ import annotations

import os, pickle, sys, time
from pathlib import Path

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
import importlib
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
    bc = pickle.load(open(CUR / "w4d_baseline_cache.pkl", "rb"))
    r2_b120, r3_b120, p1a_base120 = bc["r2_b120"], bc["r3_b120"], bc["p1a_base120"]
    sub_cache = bc["sub_cache"]

    abn = _norm_tr(RD_V3 / "track2_abn_m5b/abn_combo/opt_trades.parquet")
    y5 = _norm_tr(RD_V3 / "track1_y4a_y5/y5/opt_trades.parquet")
    stk_map = load_universal_stk_map(set(abn["code6"]) | set(y5["code6"]), min_date="2021-01-01")
    t2_abn = prepare_tier2_candidates(abn, "Abn_1s", prev_all, rp["mkt_amt_t"], rp["ice_3d_max"], min_amt_t=1.3, sub_prio=0.0)
    t2_dual = pd.concat([t2_abn, prepare_tier2_candidates(y5, "Y5_2s", prev_all, rp["mkt_amt_t"], rp["ice_3d_max"], min_amt_t=1.3, sub_prio=0.1)], ignore_index=True)

    specs = [
        ("Arch2_T9a_S6_Gold_pA", "S5_T9a(13F)+L2M30+控异动V3(>=1.3T,plan_A)", v2_pa, v3_pa, t2_abn, "plan_A"),
        ("Arch2_T9a_S6_Gold_pB", "S5_T9a(13F)+L2M30+控异动V3(>=1.3T,plan_B)", v2_pa, v3_pa, t2_abn, "plan_B"),
        ("Arch3_T9a_S6_Dual_pA", "S5_T9a(13F)+L2M30+控异动+Y5(>=1.3T,plan_A)", v2_pa, v3_pa, t2_dual, "plan_A"),
        ("Arch3_T9a_S6_Dual_pB", "S5_T9a(13F)+L2M30+控异动+Y5(>=1.3T,plan_B)", v2_pa, v3_pa, t2_dual, "plan_B"),
    ]
    extra_rows = []
    for aid, note, v2_d, v3_d, t2_d, ym in specs:
        dr2_f, dr3_f = {}, {}
        res2_120 = res3_120 = None
        for fb in FEES:
            r2 = run_unified_forward_mirror(base["assets"], v2_d, t2_d, stk_map, ctx["rk_h"], cal_h, prev_all, rp["hs300_map"], fee_bps=fb, yield_mode=ym, n_slots=1)
            r3 = run_unified_forward_mirror(base["assets"], v3_d, t2_d, stk_map, ctx["rk_l"], cal_l, prev_all, rp["hs300_map"], fee_bps=fb, yield_mode=ym, n_slots=1, zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, mkt_amt_map=rp["mkt_amt_t"])
            dr2_f[int(fb)], dr3_f[int(fb)] = r2["dr"], r3["dr"]
            if int(fb) == 120:
                res2_120, res3_120 = r2, r3
        st2 = strip_luck_vs_base(base["assets"], v2_base, r2_b120["tdf"], v2_d, t2_d, res2_120, stk_map, ctx["rk_h"], cal_h, prev_all, rp["hs300_map"], 120.0, ym, 1)
        st3 = strip_luck_vs_base(base["assets"], v3_base, r3_b120["tdf"], v3_d, t2_d, res3_120, stk_map, ctx["rk_l"], cal_l, prev_all, rp["hs300_map"], 120.0, ym, 1, zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, mkt_amt_map=rp["mkt_amt_t"])
        mc_dr2, mc_dr3, mc_m2, mc_m3, mc_5y = [], [], [], [], []
        for s in range(200):
            m2r = run_unified_forward_mirror(base["assets"], v2_d, t2_d, stk_map, ctx["rk_h"], cal_h, prev_all, rp["hs300_map"], fee_bps=150.0, yield_mode=ym, n_slots=1, rand_seed=s)["dr"]
            m3r = run_unified_forward_mirror(base["assets"], v3_d, t2_d, stk_map, ctx["rk_l"], cal_l, prev_all, rp["hs300_map"], fee_bps=150.0, yield_mode=ym, n_slots=1, rand_seed=s, zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, mkt_amt_map=rp["mkt_amt_t"])["dr"]
            mc_dr2.append(m2r); mc_dr3.append(m3r)
            mc_m2.append(float(np.prod(1.0 + m2r))); mc_m3.append(float(np.prod(1.0 + m3r)))
            mc_5y.append(mc_m2[-1] * mc_m3[-1])
        tdf2, tdf3 = res2_120["tdf"], res3_120["tdf"]
        nt2_2 = int(tdf2["is_tier2"].fillna(False).sum()) if not tdf2.empty else 0
        nt2_3 = int(tdf3["is_tier2"].fillna(False).sum()) if not tdf3.empty else 0
        row = m01._pack_arch_row(aid, note, res2_120["cal"], res2_120["c300"], dr2_f, res3_120["cal"], res3_120["c300"], dr3_f, p1a_base120, st2, st3, mc_m2, mc_m3, mc_5y, nt2_2, nt2_3, st3["drop_n"], len(res3_120["blocked_events"]), len(tdf2), len(tdf3))
        extra_rows.append(row)
        bc["stored"][aid] = {"dr2": dr2_f, "dr3": dr3_f, "st2": st2, "st3": st3, "mc_dr2": mc_dr2, "mc_dr3": mc_dr3, "tdf2": tdf2, "tdf3": tdf3, "res2": res2_120, "res3": res3_120}
        print(f"[{aid:28s}] M2_120={row['M2_120x']:8.1f}x M3_120={row['M3_120x']:9.1f}x stC={row['M3_stripCasc_120x']:9.1f}x p10={row['M3_rand150_p10']:8.1f}x", flush=True)

    # Also 90/10 & 85/15 splits for T9a Gold_pA
    cal2, c3_2 = r2_b120["cal"], r2_b120["c300"]
    cal3, c3_3 = r3_b120["cal"], r3_b120["c300"]
    for sid, note, main_k, w_m, sub_k in [
        ("Arch5e_Split_90_10_T9a_Gold_pA", "90%T9a_Gold_pA + 10%Sub4(Y4a+M5b+C1+D20)", "Arch2_T9a_S6_Gold_pA", 0.90, "Sub4_Opt"),
        ("Arch6d_Split_85_15_T9a_Gold_pA", "85%T9a_Gold_pA + 15%Sub4(Y4a+M5b+C1+D20)", "Arch2_T9a_S6_Gold_pA", 0.85, "Sub4_Opt"),
    ]:
        w_s = 1.0 - w_m
        m_obj, s_obj = bc["stored"][main_k], sub_cache[sub_k]
        dr2_f = {int(f): w_m * m_obj["dr2"][int(f)] + w_s * s_obj["dr2"][int(f)] for f in FEES}
        dr3_f = {int(f): w_m * m_obj["dr3"][int(f)] + w_s * s_obj["dr3"][int(f)] for f in FEES}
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
        extra_rows.append(m01._pack_arch_row(sid, note, cal2, c3_2, dr2_f, cal3, c3_3, dr3_f, p1a_base120, _cs(m_obj["st2"], s_obj["dr2"][120], cal2, c3_2, "2021-11-16", "2024-12-31"), _cs(m_obj["st3"], s_obj["dr3"][120], cal3, c3_3, "2025-02-13", str(cal3[-1])), mc_m2, mc_m3, [mc_m2[i]*mc_m3[i] for i in range(200)]))

    df_prev = pd.read_csv(CUR / "w4d_arch_showdown_matrix.csv")
    df_prev = df_prev[~df_prev["arch_id"].isin({r["arch_id"] for r in extra_rows})]
    df_new = pd.concat([df_prev, pd.DataFrame(extra_rows)], ignore_index=True)
    df_new.to_csv(CUR / "w4d_arch_showdown_matrix.csv", index=False)
    with open(CUR / "w4d_baseline_cache.pkl", "wb") as f:
        pickle.dump(bc, f)
    print(f"Updated w4d_arch_showdown_matrix.csv ({len(df_new)} rows) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
