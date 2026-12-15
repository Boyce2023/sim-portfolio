#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_stage5_gate5_s6.py — Stage 5: S6.0 Gate 5 Forward Mirror across 4 placements + stripCasc + Sub5 blend."""
from __future__ import annotations

import gc
import json
import os
import pickle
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

CUR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
S5_CACHE = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/s5_p13_baseline_cache.pkl"
W4D_DIR = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w4d_capital_and_ablation"
RD_V3 = SIM / "backtests_astock/rd_subacct_v3_opt_20261214"
GATE5_DIR = SIM / "backtests_astock/rd_abn10d_oneboard_veto_20261215"

for _p in (
    CUR, GATE5_DIR, W4D_DIR,
    SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track4_v3_critic",
    SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/regime_prio",
    SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _lib_prewave as lp  # noqa: E402
import _rp_common as rpc  # noqa: E402
import _rp_eval_fast as rpe  # noqa: E402
import _fm_pit_audit as pa  # noqa: E402
from _t2_yield_data import load_universal_stk_map  # noqa: E402
from s5_tier2_uncond_yield_engine import prepare_tier2_candidates  # noqa: E402
from run_stage2_full_showdown import _norm_tr  # noqa: E402
from _gate5_engine_helper import compute_d15_window, run_s6_forward_mirror, strip_luck_vs_ref  # noqa: E402
from _w4d_eval_engine import compute_perf_stats, eval_subaccount_dr  # noqa: E402

S42_PRIO = {"s_3to4": 1.0, "s_high": 2.0, "s_2to3": 4.0, "s_4to5": 4.5, "s_1to2": 5.0,
            "s_fangong": 12.0, "s_20cm_l4_v11": 13.0, "s_20cm_l2_inst": 13.0, "s_20cm_l1_lowopen": 13.0}
P421 = {"s_20cm_l4_v11": 1.0, "s_20cm_l2_inst": 2.0, "s_20cm_l1_lowopen": 3.0}


def _to_tier1_df(df: pd.DataFrame, prev_all: dict[str, str], ice_3d_max: dict[str, int], sid: str = "s_duli_abn", max_mkt_t: float | None = None) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    rows = []
    for r in df.to_dict("records"):
        if max_mkt_t is not None and float(r.get("mkt_t", 0.0)) >= max_mkt_t:
            continue
        bd = str(r["buy_date"])[:10]
        bh = int(r["buy_hhmm"])
        prev_td = prev_all.get(bd, "")
        sd = str(r["orig_sig_date"])[:10] if bh < 1450 else prev_td
        zd_k = prev_td if bh >= 1450 else sd
        rows.append({
            "buy_date": bd, "sig_date": sd, "buy_hhmm": bh,
            "exit_date": str(r["exit_date"])[:10], "exit_hhmm": int(r["exit_hhmm"]),
            "code6": str(r["code6"]).zfill(6), "name": str(r["name"]),
            "sid": sid, "strategy": sid, "tier": sid,
            "score": float(r.get("t_amt_yi", 0.0)), "gross_ret": float(r["gross_ret"]),
            "net_ret": float(r["net_ret_080"]), "is_untrig": False,
            "mtm_pairs_json": str(r["mtm_pairs_json"]), "tie_amt_bps": float(r.get("t_amt_yi", 0.0)),
            "is_wide": False, "mkt_ice_3d_max": int(ice_3d_max.get(zd_k, 0)),
        })
    return pd.DataFrame(rows)


def _to_t2_input(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["sig_date"] = d["orig_sig_date"].astype(str).str[:10]
    d["score"] = d["t_amt_yi"].astype(float)
    return _norm_tr_df(d)


def _norm_tr_df(d: pd.DataFrame) -> pd.DataFrame:
    out = d.copy()
    out["buy_date"] = out["buy_date"].astype(str).str[:10]
    out["exit_date"] = out["exit_date"].astype(str).str[:10]
    out["code6"] = out["code6"].astype(str).str.zfill(6)
    return out


def main() -> None:
    t0 = time.time()
    s5 = pickle.load(open(S5_CACHE, "rb"))
    w4d = pickle.load(open(W4D_DIR / "w4d_s5_plus_cache.pkl", "rb"))
    cal_h, cal_l = s5["cal_h"], s5["cal_l"]
    prev_all, mkt_amt_t, hs300_map = s5["prev_all"], s5["mkt_amt_t"], s5["hs300_map"]
    v2_pa, v3_pa = w4d["v2_plus_a"].copy(), w4d["v3_plus_a"].copy()

    abn_raw = _norm_tr(RD_V3 / "track2_abn_m5b/abn_combo/opt_trades.parquet")
    d4b_raw = _norm_tr(RD_V3 / "track3_20cm_4b/duli4b/opt_trades.parquet")
    t2_abn = prepare_tier2_candidates(abn_raw, "Abn_1s", prev_all, mkt_amt_t, s5["ice_3d_max"], min_amt_t=1.3, sub_prio=0.0)
    t2_d4b = prepare_tier2_candidates(d4b_raw, "Duli4b", prev_all, mkt_amt_t, s5["ice_3d_max"], min_amt_t=1.3, sub_prio=0.5)

    pw_names = ["RB_Core_PW12_3_5B_1.3T_WC5", "RB_Wide_PWAll_3_5B_1.3T_WC5", "RA_Core_PW12_3_5B_1.3T_WC5", "RA_Wide_PWAll_3_5B_1.3T_WC5"]
    pw_dfs = {nm: pd.read_parquet(lp.CACHE_DIR / f"trades_{nm}.parquet") for nm in pw_names}

    all_codes: set[str] = set(t2_abn["code6"]) | set(t2_d4b["code6"])
    for dfx in list(pw_dfs.values()) + [v2_pa, v3_pa]:
        for c6s in dfx["code6"].astype(str):
            for p in c6s.split("|"):
                if p.strip().isdigit(): all_codes.add(p.strip().zfill(6))
        if "legs_json" in dfx.columns:
            for lj in dfx["legs_json"].dropna():
                for lg in json.loads(lj): all_codes.add(str(lg["code6"]).zfill(6))

    stk_map = load_universal_stk_map(all_codes, min_date="2021-01-01")
    zdjk_fn = pa.make_strict_zdjk_checker(pa.load_zdjk_records())
    all_dts = sorted(set(cal_h) | set(cal_l))
    amt_t1_by_dt = {d: float(mkt_amt_t.get(prev_all.get(d, ""), np.nan)) for d in all_dts}

    def _mk_rk(prio_h_ext: dict, prio_l_ext: dict):
        return (rpe.make_regime_rank_fn(amt_t1_by_dt, prio_h_ext, P421, [], True),
                rpe.make_regime_rank_fn(amt_t1_by_dt, prio_l_ext, rpc.S45_SUB_DEFAULT, [], True))

    rk_h, rk_l = _mk_rk(S42_PRIO, rpc.S45_PRIO_DEFAULT)
    rk_h_p02, rk_l_p02 = _mk_rk({**S42_PRIO, "s_duli_abn": 0.2}, {**rpc.S45_PRIO_DEFAULT, "s_duli_abn": 0.15})
    rk_h_p30, rk_l_p30 = _mk_rk({**S42_PRIO, "s_duli_abn": 3.0}, {**rpc.S45_PRIO_DEFAULT, "s_duli_abn": 3.0})

    # Precompute 00_S6_Baseline & verify exact parity
    b2_80 = run_s6_forward_mirror(v2_pa, t2_abn, stk_map, rk_h, cal_h, prev_all, hs300_map, 80.0, 30.0, "plan_A")
    b3_80 = run_s6_forward_mirror(v3_pa, t2_abn, stk_map, rk_l, cal_l, prev_all, hs300_map, 80.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
    b2_120 = run_s6_forward_mirror(v2_pa, t2_abn, stk_map, rk_h, cal_h, prev_all, hs300_map, 120.0, 30.0, "plan_A")
    b3_120 = run_s6_forward_mirror(v3_pa, t2_abn, stk_map, rk_l, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
    m2_chk = compute_d15_window(b2_80, "2021-11-16", "2024-12-31")["nav"]
    m3_chk = compute_d15_window(b3_80, "2025-02-13", cal_l[-1])["nav"]
    p3_chk = compute_d15_window(b3_80, "2026-01-01", cal_l[-1])["nav"]
    print(f"[PARITY 00_S6_Baseline 80bps] M2={m2_chk:.2f}x(tgt 47304.82) M3={m3_chk:.2f}x(tgt 161438.04) P3={p3_chk:.2f}x(tgt 581.26)", flush=True)
    assert abs(m2_chk - 47304.8212) < 1.0 and abs(m3_chk - 161438.0437) < 1.0 and abs(p3_chk - 581.2591) < 0.1

    def _t2(nm: str, sp: float = 0.2) -> pd.DataFrame:
        return prepare_tier2_candidates(_to_t2_input(pw_dfs[nm]), nm[:12], prev_all, mkt_amt_t, s5["ice_3d_max"], min_amt_t=1.3, sub_prio=sp)

    def _t1_comb(base_df: pd.DataFrame, nm: str, max_m: float | None = None) -> pd.DataFrame:
        add = _to_tier1_df(pw_dfs[nm], prev_all, s5["ice_3d_max"], sid="s_duli_abn", max_mkt_t=max_m)
        return pd.concat([base_df, add], ignore_index=True)

    specs = [
        ("00_S6_Baseline", "S6.0基准(不含独立四板)", v2_pa, v3_pa, t2_abn, rk_h, rk_l),
        # Placement (i): Tier 2 Tail (14:55) plan_A yield + compare vs s_duli_4b
        ("P1_T2_RB_Core_AfterAbn", "第2层尾盘:RB_Core排控异动后", v2_pa, v3_pa, pd.concat([t2_abn, _t2("RB_Core_PW12_3_5B_1.3T_WC5", 0.2)], ignore_index=True), rk_h, rk_l),
        ("P1_T2_RB_Wide_AfterAbn", "第2层尾盘:RB_Wide排控异动后", v2_pa, v3_pa, pd.concat([t2_abn, _t2("RB_Wide_PWAll_3_5B_1.3T_WC5", 0.2)], ignore_index=True), rk_h, rk_l),
        ("P1_T2_Duli4b_AfterAbn", "对照:第2层独立四板排控异动后", v2_pa, v3_pa, pd.concat([t2_abn, t2_d4b], ignore_index=True), rk_h, rk_l),
        ("P1_T2_RB_Core_WithD4b", "第2层尾盘:RB_Core(0.2)+D4b(0.5)", v2_pa, v3_pa, pd.concat([t2_abn, _t2("RB_Core_PW12_3_5B_1.3T_WC5", 0.2), t2_d4b], ignore_index=True), rk_h, rk_l),
        # Placement (ii): Tier 2 Morning (09:25) plan_A yield after s_abn12
        ("P2_T2_RA_Core_AfterAbn", "第2层早盘:RA_Core排控异动后", v2_pa, v3_pa, pd.concat([t2_abn, _t2("RA_Core_PW12_3_5B_1.3T_WC5", 0.2)], ignore_index=True), rk_h, rk_l),
        ("P2_T2_RA_Wide_AfterAbn", "第2层早盘:RA_Wide排控异动后", v2_pa, v3_pa, pd.concat([t2_abn, _t2("RA_Wide_PWAll_3_5B_1.3T_WC5", 0.2)], ignore_index=True), rk_h, rk_l),
        # Placement (iv): High-priority Tier 1 slot stealing (like s_5ban)
        ("P4_T1_RB_Core_p02", "主仓高顺位p0.2(尾盘RB_Core)", _t1_comb(v2_pa, "RB_Core_PW12_3_5B_1.3T_WC5"), _t1_comb(v3_pa, "RB_Core_PW12_3_5B_1.3T_WC5"), t2_abn, rk_h_p02, rk_l_p02),
        ("P4_T1_RA_Core_p02", "主仓高顺位p0.2(早盘RA_Core)", _t1_comb(v2_pa, "RA_Core_PW12_3_5B_1.3T_WC5"), _t1_comb(v3_pa, "RA_Core_PW12_3_5B_1.3T_WC5"), t2_abn, rk_h_p02, rk_l_p02),
        ("P4_T1_RA_Wide_p02", "主仓高顺位p0.2(早盘RA_Wide)", _t1_comb(v2_pa, "RA_Wide_PWAll_3_5B_1.3T_WC5"), _t1_comb(v3_pa, "RA_Wide_PWAll_3_5B_1.3T_WC5"), t2_abn, rk_h_p02, rk_l_p02),
        ("P4_T1_RA_Core_p30", "主仓中顺位p3.0(早盘RA_Core)", _t1_comb(v2_pa, "RA_Core_PW12_3_5B_1.3T_WC5"), _t1_comb(v3_pa, "RA_Core_PW12_3_5B_1.3T_WC5"), t2_abn, rk_h_p30, rk_l_p30),
        ("P4_T1_RA_Core_13_22T", "主仓高顺位p0.2(RA_Core [1.3,2.2T))", _t1_comb(v2_pa, "RA_Core_PW12_3_5B_1.3T_WC5", 2.2), _t1_comb(v3_pa, "RA_Core_PW12_3_5B_1.3T_WC5", 2.2), t2_abn, rk_h_p02, rk_l_p02),
        ("P2_T2_RA_Core_BeforeAbn", "第2层早盘:RA_Core排控异动前", v2_pa, v3_pa, pd.concat([_t2("RA_Core_PW12_3_5B_1.3T_WC5", -0.1), t2_abn], ignore_index=True), rk_h, rk_l),
    ]

    _, c3_px, c3_ret, _ = lp.load_indices()
    cal_full = sorted(c3_px.keys())
    rows, diff_rows, exec_rows = [], [], []
    mc_targets = {"00_S6_Baseline", "P1_T2_RB_Core_AfterAbn", "P2_T2_RA_Core_AfterAbn", "P2_T2_RA_Wide_AfterAbn", "P4_T1_RA_Core_p02", "P4_T1_RA_Core_p30"}
    base_res = {"h_80": b2_80, "l_80": b3_80, "h_120": b2_120, "l_120": b3_120}

    for sid_tag, desc, d_h, d_l, t2_df, rkh, rkl in specs:
        u1 = True
        r2_80 = b2_80 if sid_tag == "00_S6_Baseline" else run_s6_forward_mirror(d_h, t2_df, stk_map, rkh, cal_h, prev_all, hs300_map, 80.0, 30.0, "plan_A")
        r3_80 = b3_80 if sid_tag == "00_S6_Baseline" else run_s6_forward_mirror(d_l, t2_df, stk_map, rkl, cal_l, prev_all, hs300_map, 80.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=u1, mkt_amt_map=mkt_amt_t)
        r2_120 = b2_120 if sid_tag == "00_S6_Baseline" else run_s6_forward_mirror(d_h, t2_df, stk_map, rkh, cal_h, prev_all, hs300_map, 120.0, 30.0, "plan_A")
        r3_120 = b3_120 if sid_tag == "00_S6_Baseline" else run_s6_forward_mirror(d_l, t2_df, stk_map, rkl, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=u1, mkt_amt_map=mkt_amt_t)

        if sid_tag == "00_S6_Baseline":
            m2_sc80, m3_sc80, m3_sc120 = compute_d15_window(r2_80, "2021-11-16", "2024-12-31")["nav"], compute_d15_window(r3_80, "2025-02-13", cal_l[-1])["nav"], compute_d15_window(r3_120, "2025-02-13", cal_l[-1])["nav"]
            m2_d, m2_sw, m2_ca, m2_ul = 0, 0, 0, 0
            m3_d, m3_sw, m3_ca, m3_ul, m3_add1_80 = 0, 0, 0, 0, m3_sc80
            p3_sc80 = compute_d15_window(r3_80, "2026-01-01", cal_l[-1])["nav"]
        else:
            sl_h80 = strip_luck_vs_ref(v2_pa, b2_80["tdf"], d_h, t2_df, r2_80, stk_map, rkh, cal_h, prev_all, hs300_map, 80.0, "plan_A", ref_t2_df=t2_abn)
            sl_l80 = strip_luck_vs_ref(v3_pa, b3_80["tdf"], d_l, t2_df, r3_80, stk_map, rkl, cal_l, prev_all, hs300_map, 80.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=u1, mkt_amt_map=mkt_amt_t, ref_t2_df=t2_abn)
            sl_l120 = strip_luck_vs_ref(v3_pa, b3_120["tdf"], d_l, t2_df, r3_120, stk_map, rkl, cal_l, prev_all, hs300_map, 120.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=u1, mkt_amt_map=mkt_amt_t, ref_t2_df=t2_abn)
            m2_sc80 = compute_d15_window(sl_h80["res_casc"], "2021-11-16", "2024-12-31")["nav"]
            m3_sc80 = compute_d15_window(sl_l80["res_casc"], "2025-02-13", cal_l[-1])["nav"]
            m3_add1_80 = compute_d15_window(sl_l80["res_add1"], "2025-02-13", cal_l[-1])["nav"]
            p3_sc80 = compute_d15_window(sl_l80["res_casc"], "2026-01-01", cal_l[-1])["nav"]
            m3_sc120 = compute_d15_window(sl_l120["res_casc"], "2025-02-13", cal_l[-1])["nav"]
            m2_d, m2_sw, m2_ca, m2_ul = sl_h80["drop_n"], sl_h80["swap_n"], sl_h80["casc_n"], sl_h80["unlock_n"]
            m3_d, m3_sw, m3_ca, m3_ul = sl_l80["drop_n"], sl_l80["swap_n"], sl_l80["casc_n"], sl_l80["unlock_n"]
            for kind, keys in [("DROP", sl_l80["dr"]), ("SWAP", sl_l80["swaps"]), ("UNLOCK", sl_l80["unlocks"]), ("CASCADE", sl_l80["cascs"])]:
                for k in keys:
                    src_map = sl_l80["b_keys"] if kind == "DROP" else sl_l80["v_keys"]
                    nm_s, nr_s = src_map.get(k, ("", np.nan))
                    diff_rows.append({"spec": sid_tag, "diff_type": kind, "buy_date": k[0], "sid": k[1], "code6": k[2], "name": nm_s, "net_ret_080": round(nr_s, 4)})

        mc150_p10_m3, mc150_med_m3, mc150_beat_m3 = np.nan, np.nan, np.nan
        if sid_tag in mc_targets:
            navs_mc = []
            for sd_i in range(200):
                rmc = run_s6_forward_mirror(d_l, t2_df, stk_map, rkl, cal_l, prev_all, hs300_map, 150.0, 30.0, "plan_A", rand_seed=7000 + sd_i, zdjk_fn=zdjk_fn, apply_u1_zdjk=u1, mkt_amt_map=mkt_amt_t)
                navs_mc.append(compute_d15_window(rmc, "2025-02-13", cal_l[-1])["nav"])
            arr_mc = np.array(navs_mc, dtype=float)
            mc150_p10_m3, mc150_med_m3, mc150_beat_m3 = round(float(np.percentile(arr_mc, 10)), 1), round(float(np.median(arr_mc)), 1), round(float((arr_mc > 1.0).mean() * 100.0), 1)

        t3 = r3_80["tdf"]
        pw_exec = t3[t3["strategy"].astype(str).str.startswith(("RB_", "RA_")) | (t3["sid"].astype(str) == "s_duli_abn")] if not t3.empty else pd.DataFrame()
        for r in pw_exec.to_dict("records"):
            exec_rows.append({"spec": sid_tag, "buy_date": r["buy_date"], "buy_hhmm": r["buy_hhmm"], "exit_date": r["exit_date"], "exit_hhmm": r["exit_hhmm"],
                              "code6": r["code6"], "name": r.get("name", ""), "sid": r["sid"], "strategy": r["strategy"], "net_ret_080": round(float(r["net_ret"]), 4), "was_yielded": bool(r.get("was_yielded", False))})

        w_m2 = compute_d15_window(r2_80, "2021-11-16", "2024-12-31")
        w_m3 = compute_d15_window(r3_80, "2025-02-13", cal_l[-1])
        w_m3_120 = compute_d15_window(r3_120, "2025-02-13", cal_l[-1])
        w_25 = compute_d15_window(r3_80, "2025-02-13", "2025-12-31")
        w_26 = compute_d15_window(r3_80, "2026-01-01", cal_l[-1])
        w_26_120 = compute_d15_window(r3_120, "2026-01-01", cal_l[-1])
        w_26h2 = compute_d15_window(r3_80, "2026-07-01", cal_l[-1])
        w_2610 = compute_d15_window(r3_80, "2026-10-09", cal_l[-1])

        rows.append({
            "spec": sid_tag, "desc": desc, "pw_n_m3": int(len(pw_exec)), "pw_wr_m3%": round(float((pw_exec["net_ret"] > 0).mean() * 100.0), 1) if not pw_exec.empty else 0.0,
            "yield_n_m3": int(sum(1 for e in r3_80["yield_events"] if str(e.get("from", "")).startswith(("RB_", "RA_")))),
            "M2_nav80": w_m2["nav"], "M2_stripCasc80": m2_sc80, "M2_mdd80%": w_m2["mdd%"], "M2_drop": m2_d, "M2_swap": m2_sw, "M2_casc": m2_ca, "M2_unlock": m2_ul,
            "M3_nav80": w_m3["nav"], "M3_stripCasc80": m3_sc80, "M3_stripAdd1_80": m3_add1_80, "M3_mdd80%": w_m3["mdd%"], "M3_ex300_pp": w_m3["ex300_pp"],
            "M3_nav120": w_m3_120["nav"], "M3_stripCasc120": m3_sc120, "M3_mdd120%": w_m3_120["mdd%"],
            "M3_drop": m3_d, "M3_swap": m3_sw, "M3_casc": m3_ca, "M3_unlock": m3_ul,
            "P2_25_nav80": w_25["nav"], "P3_26_nav80": w_26["nav"], "P3_26_stripCasc80": p3_sc80, "P3_26_nav120": w_26_120["nav"],
            "P4_26H2_nav80": w_26h2["nav"], "P5_2610_nav80": w_2610["nav"],
            "MC150_p10_M3": mc150_p10_m3, "MC150_med_M3": mc150_med_m3, "MC150_win%": mc150_beat_m3,
        })
        print(f"  {sid_tag:24s} | pw_n={len(pw_exec):2d} | M2={w_m2['nav']:8.1f}x(sc={m2_sc80:8.1f}x) | M3={w_m3['nav']:9.1f}x(sc={m3_sc80:9.1f}x,120={w_m3_120['nav']:8.1f}x/sc={m3_sc120:8.1f}x) | 26={w_26['nav']:6.2f}x(sc={p3_sc80:6.2f}x) | mdd={w_m3['mdd%']:6.2f}%", flush=True)

    pd.DataFrame(rows).to_csv(CUR / "gate5_s6_placements.csv", index=False)
    pd.DataFrame(diff_rows).to_csv(CUR / "gate5_s6_trade_diffs.csv", index=False)
    pd.DataFrame(exec_rows).to_csv(CUR / "gate5_s6_prewave_executed.csv", index=False)

    from _lib_gate5_sub import eval_placement3_subaccount
    sub_df, corr_df = eval_placement3_subaccount(pw_dfs, cal_full, c3_ret, cal_h, cal_l, base_res)
    sub_df.to_csv(CUR / "gate5_subaccount_comparison.csv", index=False)
    corr_df.to_csv(CUR / "gate5_subaccount_corr120.csv", index=False)
    print(f"\n[DONE] step4_stage5_gate5_s6.py in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

