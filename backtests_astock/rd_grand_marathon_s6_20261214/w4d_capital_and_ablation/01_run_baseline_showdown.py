#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""01_run_baseline_showdown.py — Run 100% Same-Capital Architecture Showdown (Arch0..Arch3, Arch5..Arch7)."""
from __future__ import annotations

import json, os, pickle, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
W3_DIR = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration"
T4_DIR = SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track4_v3_critic"
RD_V3 = SIM / "backtests_astock/rd_subacct_v3_opt_20261214"
for _p in (CUR, T4_DIR, W3_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _w3_joint_eval import load_track1_fast_ctx  # noqa: E402
from _t2_yield_data import load_universal_stk_map  # noqa: E402
from s5_tier2_uncond_yield_engine import prepare_tier2_candidates  # noqa: E402
from run_stage2_full_showdown import _norm_tr  # noqa: E402
from _w4d_eval_engine import (  # noqa: E402
    compute_perf_stats,
    eval_subaccount_dr,
    run_unified_forward_mirror,
    strip_luck_vs_base,
)

FEES = (80.0, 120.0, 150.0, 200.0)


def _stitch(r2_dr: np.ndarray, r2_c3: np.ndarray, r2_cal: np.ndarray, r3_dr: np.ndarray, r3_c3: np.ndarray, r3_cal: np.ndarray):
    cal = np.concatenate([r2_cal, r3_cal])
    dr = np.concatenate([r2_dr, r3_dr])
    c3 = np.concatenate([r2_c3, r3_c3])
    return cal, dr, c3


def _load_sub_legs() -> dict[str, tuple[pd.DataFrame, int]]:
    return {
        "Y4a_1s": (_norm_tr(RD_V3 / "track1_y4a_y5/y4a/opt_trades.parquet"), 1),
        "M5b_1s": (_norm_tr(RD_V3 / "track2_abn_m5b/m5b/opt_trades.parquet"), 1),
        "C1_2s": (_norm_tr(RD_V3 / "track3_20cm_4b/c1_deepdip/opt_trades.parquet"), 2),
        "Duli20_2s": (_norm_tr(RD_V3 / "track3_20cm_4b/duli20cm/opt_trades.parquet"), 2),
        "Abn_1s": (_norm_tr(RD_V3 / "track2_abn_m5b/abn_combo/opt_trades.parquet"), 1),
        "Y5_2s": (_norm_tr(RD_V3 / "track1_y4a_y5/y5/opt_trades.parquet"), 2),
    }


def _pack_arch_row(
    name: str,
    note: str,
    cal2: np.ndarray, c3_2: np.ndarray, dr2_by_fee: dict[int, np.ndarray],
    cal3: np.ndarray, c3_3: np.ndarray, dr3_by_fee: dict[int, np.ndarray],
    p1a_base120: float,
    st_m2: dict[str, Any], st_m3: dict[str, Any],
    mc_m2: list[float], mc_m3: list[float], mc_5y: list[float],
    n_t2_m2: int = 0, n_t2_m3: int = 0, drop_m3: int = 0, blk_m3: int = 0,
    n_tr_m2: int = 0, n_tr_m3: int = 0,
) -> dict[str, Any]:
    cal5, c3_5 = np.concatenate([cal2, cal3]), np.concatenate([c3_2, c3_3])
    hi_l = str(cal3[-1])
    row: dict[str, Any] = {"arch_id": name, "note": note, "M2_n_tr": n_tr_m2, "M3_n_tr": n_tr_m3, "M2_n_t2": n_t2_m2, "M3_n_t2": n_t2_m3, "M3_drop_s5": drop_m3, "M3_blk": blk_m3}
    for fb in FEES:
        fi = int(fb)
        dr5 = np.concatenate([dr2_by_fee[fi], dr3_by_fee[fi]])
        pm2 = compute_perf_stats(cal2, dr2_by_fee[fi], c3_2, "2021-11-16", "2024-12-31")
        pp1a = compute_perf_stats(cal2, dr2_by_fee[fi], c3_2, "2021-11-16", "2024-09-23")
        pm3 = compute_perf_stats(cal3, dr3_by_fee[fi], c3_3, "2025-02-13", hi_l)
        pp2 = compute_perf_stats(cal3, dr3_by_fee[fi], c3_3, "2025-02-13", "2025-12-31")
        pp3 = compute_perf_stats(cal3, dr3_by_fee[fi], c3_3, "2026-01-01", hi_l)
        pp4 = compute_perf_stats(cal3, dr3_by_fee[fi], c3_3, "2026-07-01", hi_l)
        p5y = compute_perf_stats(cal5, dr5, c3_5, "2021-11-16", hi_l)
        row[f"M2_{fi}x"], row[f"M2_mdd{fi}%"] = pm2["nav"], pm2["mdd%"]
        row[f"P1a_{fi}x"], row[f"P2_{fi}x"], row[f"P3_{fi}x"], row[f"P4_{fi}x"] = pp1a["nav"], pp2["nav"], pp3["nav"], pp4["nav"]
        row[f"M3_{fi}x"], row[f"M3_mdd{fi}%"] = pm3["nav"], pm3["mdd%"]
        row[f"5Y_{fi}x"], row[f"5Y_mdd{fi}%"] = p5y["nav"], p5y["mdd%"]
        if fi == 120:
            row["P1a_damage%"] = round((pp1a["nav"] / max(p1a_base120, 1e-9) - 1.0) * 100.0, 2)
            row["M2_sharpe120"], row["M2_calmar120"] = pm2["sharpe"], pm2["calmar"]
            row["M2_m_wr%"] = f"{pm2['pos_m']}/{pm2['tot_m']}({pm2['m_wr%']}%)"
            row["M2_ex300_120x"] = pm2["ex300_x"]
            row["M3_sharpe120"], row["M3_calmar120"] = pm3["sharpe"], pm3["calmar"]
            row["M3_m_wr%"] = f"{pm3['pos_m']}/{pm3['tot_m']}({pm3['m_wr%']}%)"
            row["M3_ex300_120x"], row["M3_ex300_120pp"] = pm3["ex300_x"], pm3["ex300_pp"]
            row["5Y_sharpe120"], row["5Y_calmar120"] = p5y["sharpe"], p5y["calmar"]
            row["5Y_m_wr%"] = f"{p5y['pos_m']}/{p5y['tot_m']}({p5y['m_wr%']}%)"
            row["5Y_ex300_120x"] = p5y["ex300_x"]

    row.update({
        "M2_stripCasc_120x": st_m2["stripCasc_120x"], "M2_stripAdd1_120x": st_m2["stripAddTop1_120x"],
        "M2_stripAdd3_120x": st_m2["stripAddTop3_120x"], "M2_portEx1_120x": st_m2["port_exTop1_120x"],
        "M2_portEx3_120x": st_m2["port_exTop3_120x"], "M2_casc_n": st_m2["casc_n"],
        "M3_stripCasc_120x": st_m3["stripCasc_120x"], "M3_stripAdd1_120x": st_m3["stripAddTop1_120x"],
        "M3_stripAdd3_120x": st_m3["stripAddTop3_120x"], "M3_portEx1_120x": st_m3["port_exTop1_120x"],
        "M3_portEx3_120x": st_m3["port_exTop3_120x"], "M3_casc_n": st_m3["casc_n"],
        "M2_rand150_p10": round(float(np.percentile(mc_m2, 10)), 4),
        "M3_rand150_p10": round(float(np.percentile(mc_m3, 10)), 4),
        "5Y_rand150_p10": round(float(np.percentile(mc_5y, 10)), 4),
        "M3_rand150_win%": round(float(np.mean([x > 1.0 for x in mc_m3]) * 100.0), 1),
    })
    return row


def main() -> None:
    t0 = time.time()
    ctx = load_track1_fast_ctx()
    cache, base = ctx["cache"], ctx["base"]
    rp, prev_all = base["raw_pit"], base["prev_all"]
    cal_h, cal_l = cache["cal_h"], cache["cal_l"]
    plus_cache = pickle.load(open(CUR / "w4d_s5_plus_cache.pkl", "rb"))
    v2_base, v3_base = cache["v2_p13"], cache["v3_clean"]
    v2_pa, v3_pa = plus_cache["v2_plus_a"], plus_cache["v3_plus_a"]
    v2_pb, v3_pb = plus_cache["v2_plus_b"], plus_cache["v3_plus_b"]

    sub_legs = _load_sub_legs()
    all_codes = set()
    for df_l, _ in sub_legs.values():
        all_codes.update(df_l["code6"].astype(str).str.zfill(6).tolist())
    stk_map = load_universal_stk_map(all_codes, min_date="2021-01-01")

    def _prep(name: str, min_amt: float = 1.3, sp: float = 0.0) -> pd.DataFrame:
        return prepare_tier2_candidates(sub_legs[name][0], name, prev_all, rp["mkt_amt_t"], rp["ice_3d_max"], min_amt_t=min_amt, sub_prio=sp)

    t2_abn = _prep("Abn_1s", 1.3, 0.0)
    t2_dual = pd.concat([_prep("Abn_1s", 1.3, 0.0), _prep("Y5_2s", 1.3, 0.1)], ignore_index=True)

    # Canonical Arch0_S5_Base 120bps baseline for luck stripping & P1a damage
    r2_b120 = run_unified_forward_mirror(base["assets"], v2_base, None, stk_map, ctx["rk_h"], cal_h, prev_all, rp["hs300_map"], fee_bps=120.0, yield_mode="no_yield", n_slots=1)
    r3_b120 = run_unified_forward_mirror(base["assets"], v3_base, None, stk_map, ctx["rk_l"], cal_l, prev_all, rp["hs300_map"], fee_bps=120.0, yield_mode="no_yield", n_slots=1, zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, mkt_amt_map=rp["mkt_amt_t"])
    p1a_base120 = compute_perf_stats(r2_b120["cal"], r2_b120["dr"], r2_b120["c300"], "2021-11-16", "2024-09-23")["nav"]

    # Precompute Subaccount Pocket 2 daily return vectors (100% same calendar cal_h & cal_l, 0 hindsight mask)
    sub4_opt = [("Y4a_1s", 0.30), ("M5b_1s", 0.25), ("C1_2s", 0.30), ("Duli20_2s", 0.15)]
    sub4_ew = [("Y4a_1s", 0.25), ("M5b_1s", 0.25), ("C1_2s", 0.25), ("Duli20_2s", 0.25)]
    sub5_opt = [("Y5_2s", 0.25), ("Y4a_1s", 0.25), ("M5b_1s", 0.20), ("C1_2s", 0.20), ("Duli20_2s", 0.10)]
    sub_cache: dict[str, dict[str, Any]] = {}
    for sname, wts in [("Sub4_Opt", sub4_opt), ("Sub4_EW", sub4_ew), ("Sub5_Opt", sub5_opt)]:
        dr2_f = {int(f): eval_subaccount_dr(sub_legs, wts, cal_h, f) for f in FEES}
        dr3_f = {int(f): eval_subaccount_dr(sub_legs, wts, cal_l, f) for f in FEES}
        mc2_s = [eval_subaccount_dr(sub_legs, wts, cal_h, 150.0, rand_seed=s) for s in range(200)]
        mc3_s = [eval_subaccount_dr(sub_legs, wts, cal_l, 150.0, rand_seed=s) for s in range(200)]
        sub_cache[sname] = {"dr2": dr2_f, "dr3": dr3_f, "mc2": mc2_s, "mc3": mc3_s}
    print(f"Subaccount pocket precomputed in {time.time()-t0:.1f}s", flush=True)

    arch_specs = [
        ("Arch0_S5_Base", "现役S5.0纯单仓", v2_base, v3_base, None, "no_yield", 1),
        ("Arch1a_S5_Plus_T9aM30", "S5.0+T9a(13F)+L2_M30", v2_pa, v3_pa, None, "no_yield", 1),
        ("Arch1_S5_Plus", "S5.0+T9b(14F)+L2_M30", v2_pb, v3_pb, None, "no_yield", 1),
        ("Arch2_S6_SingleAcct_Gold_pA", "S5_Plus+控异动V3(>=1.3T,plan_A)", v2_pb, v3_pb, t2_abn, "plan_A", 1),
        ("Arch2_S6_SingleAcct_Gold_pB", "S5_Plus+控异动V3(>=1.3T,plan_B)", v2_pb, v3_pb, t2_abn, "plan_B", 1),
        ("Arch3_S6_SingleAcct_Dual_pA", "S5_Plus+控异动+Y5(>=1.3T,plan_A)", v2_pb, v3_pb, t2_dual, "plan_A", 1),
        ("Arch3_S6_SingleAcct_Dual_pB", "S5_Plus+控异动+Y5(>=1.3T,plan_B)", v2_pb, v3_pb, t2_dual, "plan_B", 1),
        ("Arch7a_Pure_2Slot_Base", "2槽半仓滚复利(S5_Base)", v2_base, v3_base, None, "no_yield", 2),
        ("Arch7b_Pure_2Slot_Plus", "2槽半仓滚复利(S5_Plus)", v2_pb, v3_pb, None, "no_yield", 2),
        ("Arch7c_Pure_2Slot_Gold_pA", "2槽半仓滚复利(S6_Gold_pA)", v2_pb, v3_pb, t2_abn, "plan_A", 2),
    ]

    rows: list[dict[str, Any]] = []
    stored: dict[str, dict[str, Any]] = {}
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

        mc_dr2, mc_dr3 = [], []
        mc_m2, mc_m3, mc_5y = [], [], []
        for s in range(200):
            m2r = run_unified_forward_mirror(base["assets"], v2_d, t2_d, stk_map, ctx["rk_h"], cal_h, prev_all, rp["hs300_map"], fee_bps=150.0, yield_mode=ym, n_slots=nsl, rand_seed=s)["dr"]
            m3r = run_unified_forward_mirror(base["assets"], v3_d, t2_d, stk_map, ctx["rk_l"], cal_l, prev_all, rp["hs300_map"], fee_bps=150.0, yield_mode=ym, n_slots=nsl, rand_seed=s, zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, mkt_amt_map=rp["mkt_amt_t"])["dr"]
            mc_dr2.append(m2r); mc_dr3.append(m3r)
            mc_m2.append(float(np.prod(1.0 + m2r)))
            mc_m3.append(float(np.prod(1.0 + m3r)))
            mc_5y.append(float(np.prod(1.0 + m2r) * np.prod(1.0 + m3r)))

        tdf2, tdf3 = res2_120["tdf"], res3_120["tdf"]
        nt2_2 = int(tdf2["is_tier2"].fillna(False).sum()) if (not tdf2.empty and "is_tier2" in tdf2.columns) else 0
        nt2_3 = int(tdf3["is_tier2"].fillna(False).sum()) if (not tdf3.empty and "is_tier2" in tdf3.columns) else 0
        row = _pack_arch_row(
            aid, note, res2_120["cal"], res2_120["c300"], dr2_f, res3_120["cal"], res3_120["c300"], dr3_f,
            p1a_base120, st2, st3, mc_m2, mc_m3, mc_5y,
            nt2_2, nt2_3, st3["drop_n"], len(res3_120["blocked_events"]), len(tdf2), len(tdf3),
        )
        rows.append(row)
        stored[aid] = {"dr2": dr2_f, "dr3": dr3_f, "st2": st2, "st3": st3, "mc_dr2": mc_dr2, "mc_dr3": mc_dr3, "tdf2": tdf2, "tdf3": tdf3, "res2": res2_120, "res3": res3_120}
        print(f"[{aid:28s}] M2_120={row['M2_120x']:8.1f}x M3_120={row['M3_120x']:9.1f}x MDD120={row['M3_mdd120%']:6.2f}% stC={row['M3_stripCasc_120x']:9.1f}x p10_150={row['M3_rand150_p10']:8.1f}x ({time.time()-ta:.1f}s)", flush=True)

    # Split Architectures (90/10 and 85/15) on 100% same capital & calendar
    split_specs = [
        ("Arch5a_Split_90_10_Gold_pA", "90%Gold_pA + 10%Sub4(Y4a+M5b+C1+D20)", "Arch2_S6_SingleAcct_Gold_pA", 0.90, "Sub4_Opt"),
        ("Arch5b_Split_90_10_Dual_pA", "90%Dual_pA + 10%Sub4(Y4a+M5b+C1+D20)", "Arch3_S6_SingleAcct_Dual_pA", 0.90, "Sub4_Opt"),
        ("Arch5c_Split_90_10_Gold_Sub5", "90%Gold_pA + 10%Sub5(+Y5)", "Arch2_S6_SingleAcct_Gold_pA", 0.90, "Sub5_Opt"),
        ("Arch5d_Split_90_10_Gold_EW", "90%Gold_pA + 10%Sub4等权", "Arch2_S6_SingleAcct_Gold_pA", 0.90, "Sub4_EW"),
        ("Arch6a_Split_85_15_Gold_pA", "85%Gold_pA + 15%Sub4(Y4a+M5b+C1+D20)", "Arch2_S6_SingleAcct_Gold_pA", 0.85, "Sub4_Opt"),
        ("Arch6b_Split_85_15_Dual_pA", "85%Dual_pA + 15%Sub4(Y4a+M5b+C1+D20)", "Arch3_S6_SingleAcct_Dual_pA", 0.85, "Sub4_Opt"),
        ("Arch6c_Split_85_15_Gold_Sub5", "85%Gold_pA + 15%Sub5(+Y5)", "Arch2_S6_SingleAcct_Gold_pA", 0.85, "Sub5_Opt"),
    ]
    c3_2, c3_3 = stored["Arch0_S5_Base"]["res2"]["c300"], stored["Arch0_S5_Base"]["res3"]["c300"]
    cal2, cal3 = stored["Arch0_S5_Base"]["res2"]["cal"], stored["Arch0_S5_Base"]["res3"]["cal"]

    unreb_notes = []
    for sid, note, main_k, w_m, sub_k in split_specs:
        w_s = 1.0 - w_m
        m_obj, s_obj = stored[main_k], sub_cache[sub_k]
        dr2_f = {int(f): w_m * m_obj["dr2"][int(f)] + w_s * s_obj["dr2"][int(f)] for f in FEES}
        dr3_f = {int(f): w_m * m_obj["dr3"][int(f)] + w_s * s_obj["dr3"][int(f)] for f in FEES}
        # Unrebalanced pocket buy-and-hold M3 NAV at 120bps for transparency
        eq_m3 = float(np.prod(1.0 + m_obj["dr3"][120]))
        eq_s3 = float(np.prod(1.0 + s_obj["dr3"][120]))
        unreb_notes.append({"arch_id": sid, "daily_rebal_M3_120x": round(float(np.prod(1.0 + dr3_f[120])), 2), "no_rebal_M3_120x": round(w_m * eq_m3 + w_s * eq_s3, 2), "sub_only_M3_120x": round(eq_s3, 3)})

        def _comb_st(st_m: dict, d_sub: np.ndarray, lo: str, hi: str) -> dict[str, Any]:
            c_arr, c3_arr = (cal2, c3_2) if lo == "2021-11-16" else (cal3, c3_3)
            return {
                "stripCasc_120x": compute_perf_stats(c_arr, w_m * st_m["stripCasc_dr"] + w_s * d_sub, c3_arr, lo, hi)["nav"],
                "stripAddTop1_120x": compute_perf_stats(c_arr, w_m * st_m["stripAddTop1_dr"] + w_s * d_sub, c3_arr, lo, hi)["nav"],
                "stripAddTop3_120x": compute_perf_stats(c_arr, w_m * st_m["stripAddTop3_dr"] + w_s * d_sub, c3_arr, lo, hi)["nav"],
                "port_exTop1_120x": compute_perf_stats(c_arr, w_m * st_m["port_exTop1_dr"] + w_s * d_sub, c3_arr, lo, hi)["nav"],
                "port_exTop3_120x": compute_perf_stats(c_arr, w_m * st_m["port_exTop3_dr"] + w_s * d_sub, c3_arr, lo, hi)["nav"],
                "casc_n": st_m["casc_n"],
            }

        st2_c = _comb_st(m_obj["st2"], s_obj["dr2"][120], "2021-11-16", "2024-12-31")
        st3_c = _comb_st(m_obj["st3"], s_obj["dr3"][120], "2025-02-13", str(cal3[-1]))
        mc_m2 = [float(np.prod(1.0 + w_m * m_obj["mc_dr2"][s] + w_s * s_obj["mc2"][s])) for s in range(200)]
        mc_m3 = [float(np.prod(1.0 + w_m * m_obj["mc_dr3"][s] + w_s * s_obj["mc3"][s])) for s in range(200)]
        mc_5y = [mc_m2[s] * mc_m3[s] for s in range(200)]
        row = _pack_arch_row(sid, note, cal2, c3_2, dr2_f, cal3, c3_3, dr3_f, p1a_base120, st2_c, st3_c, mc_m2, mc_m3, mc_5y)
        rows.append(row)
        print(f"[{sid:28s}] M2_120={row['M2_120x']:8.1f}x M3_120={row['M3_120x']:9.1f}x MDD120={row['M3_mdd120%']:6.2f}% stC={row['M3_stripCasc_120x']:9.1f}x", flush=True)

    # Pure Subaccount reference (100% Pocket 2 on same calendar)
    s4_o = sub_cache["Sub4_Opt"]
    st_zero = {"stripCasc_120x": compute_perf_stats(cal2, s4_o["dr2"][120], c3_2, "2021-11-16", "2024-12-31")["nav"], "stripAddTop1_120x": np.nan, "stripAddTop3_120x": np.nan, "port_exTop1_120x": np.nan, "port_exTop3_120x": np.nan, "casc_n": 0}
    st_zero3 = {"stripCasc_120x": compute_perf_stats(cal3, s4_o["dr3"][120], c3_3, "2025-02-13", str(cal3[-1]))["nav"], "stripAddTop1_120x": np.nan, "stripAddTop3_120x": np.nan, "port_exTop1_120x": np.nan, "port_exTop3_120x": np.nan, "casc_n": 0}
    mc2_s4 = [float(np.prod(1.0 + x)) for x in s4_o["mc2"]]
    mc3_s4 = [float(np.prod(1.0 + x)) for x in s4_o["mc3"]]
    rows.append(_pack_arch_row("Ref_Sub4_Only_100pct", "纯2号副仓4腿对照(同日历)", cal2, c3_2, s4_o["dr2"], cal3, c3_3, s4_o["dr3"], p1a_base120, st_zero, st_zero3, mc2_s4, mc3_s4, [mc2_s4[i]*mc3_s4[i] for i in range(200)]))

    df_out = pd.DataFrame(rows)
    df_out.to_csv(CUR / "w4d_arch_showdown_matrix.csv", index=False)
    with open(CUR / "w4d_baseline_cache.pkl", "wb") as f:
        pickle.dump({"stored": stored, "sub_cache": sub_cache, "r2_b120": r2_b120, "r3_b120": r3_b120, "p1a_base120": p1a_base120, "unreb_notes": unreb_notes}, f)
    print(f"\n[BASELINE SHOWDOWN DONE in {time.time()-t0:.1f}s] -> {CUR / 'w4d_arch_showdown_matrix.csv'}")


if __name__ == "__main__":
    main()
