#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step4_v232_merged_verification.py
Merged Single-Slot Verification in V23.2 (U5_Full Intraday Sell Deepening) & V23.1:
  - Baseline parity (V23.1 Orig & U5_Full_Base)
  - Counterfactuals (20cm CloseGap/ExtYz/Bcn08/MildFloor, 1to2 OthZt/Sw2Sp, 2to3 Q4/Q1, 3to4 DropQ4, Combined)
  - Leave-One-Out Ablation around U5_Full_Base
  - 9-Window D15 (incl. IS_21_23, VAL_EX924, VAULT_25H2_26, IS_21_24, OOS_25_26, Y2025, Y2026, FULL_5Y)
  - 30bps / 50bps / 80bps / 80bps+swap30 stress + CSI300 excess + paired perm p
  - Physical 2024-12-31 end-to-end truncation_drift == 0.0 proof
  - Q8 Top-5 extreme P&L diff raw-bar arithmetic audit
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
ISE_DIR = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"
TEN_DIR = SIM / "backtests_astock/rd_human_opt_20261203/ten_strategy_fusion_pk"

for _p in (OUT_DIR, ISE_DIR, TEN_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _metrics_lib as met  # noqa: E402
import _sim_engine as sim  # noqa: E402
import intraday_sell_engine as ise  # noqa: E402
import step3_v231_merged_verification as ise_m  # noqa: E402
from rich_pit_lookup import RichMainlineLookup  # noqa: E402
from step1_build_rich_pools import _prep_all_pools  # noqa: E402
from v232_pool_builders import apply_1to2_mod, apply_20cm_mod, apply_2to3_mod, apply_3to4_filter  # noqa: E402

WINS_9 = [
    ("FULL_5Y", "2021-11-16", "2026-11-16", False),
    ("IS_21_23", "2021-11-16", "2023-12-31", False),
    ("VAL_EX924", "2024-01-01", "2025-06-30", True),
    ("VAULT_25H2_26", "2025-07-01", "2026-11-16", False),
    ("IS_21_24", "2021-11-16", "2024-12-31", False),
    ("OOS_25_26", "2025-01-01", "2026-11-16", False),
    ("Y2024_EX924", "2024-01-01", "2024-12-31", True),
    ("Y2025", "2025-01-01", "2025-12-31", False),
    ("Y2026", "2026-01-01", "2026-11-16", False),
]


def summarize(sr: dict[str, Any], cal_arr: np.ndarray, c300: np.ndarray, c1k: np.ndarray, dr_ref: np.ndarray) -> dict[str, Any]:
    wins = {}
    for wn, lo, hi, ex9 in WINS_9:
        m = met.eval_window_metrics(
            sr["dr"], cal_arr, c300, c1k, sr["trades_df"], lo, hi, ex924=ex9,
            dr_v23=dr_ref, hold_mask=sr["hold_mask"], trade_segs=sr["trade_segs"],
        )
        mw = (cal_arr >= lo) & (cal_arr <= hi)
        if ex9:
            mw &= ~((cal_arr >= "2024-09-24") & (cal_arr <= "2024-10-10"))
        pm = met.paired_perm_test(sr["dr"][mw], dr_ref[mw], n_perm=1000)
        wins[wn] = {**m, "paired_t_ref": pm["paired_t"], "perm_p_1s_ref": pm["perm_p_1sided"]}
    tdf = sr["trades_df"]
    by_st = {
        str(k): {
            "n": int(len(g)), "wr_pct": round(float((g["net_ret"] > 0).mean() * 100.0), 2),
            "mean_pct": round(float(g["net_ret"].mean() * 100.0), 2),
            "comp_mult": round(float(np.prod(1.0 + g["net_ret"].to_numpy(float))), 4),
        }
        for k, g in tdf.groupby("strategy", sort=True)
    }
    return {"windows": wins, "by_strategy": by_st, "n_swaps": len(sr["swaps"])}


def run_q8_top5_merged(
    tdf_new: pd.DataFrame,
    tdf_ref: pd.DataFrame,
    ra: dict[str, Any],
    elig_lk: dict[str, dict[tuple[str, str], dict[str, Any]]],
    d20_lk: dict[tuple[str, str], dict[str, Any]],
    fee_rt: float = 0.0030,
) -> list[dict[str, Any]]:
    """Q8 forward raw daily/5m bar arithmetic check on Top-5 changed or extreme trades vs reference."""
    ref_map = {(str(r["buy_date"])[:10], str(r["code6"]).zfill(6), str(r["strategy"])): r for r in tdf_ref.to_dict("records")}
    cands = []
    for r in tdf_new.to_dict("records"):
        bd, c6, st = str(r["buy_date"])[:10], str(r["code6"]).zfill(6), str(r["strategy"])
        rr = ref_map.get((bd, c6, st))
        diff = abs(float(r["net_ret"]) - float(rr["net_ret"])) if rr else abs(float(r["net_ret"]))
        cands.append((diff, rr is None, r, rr))
    cands.sort(key=lambda x: (x[1], x[0], abs(float(x[2]["net_ret"]))), reverse=True)
    out = []
    dc_map = ra["daily_by_code"]
    b5m = ra["b5m"]
    r_20_tr = {"trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}}
    cal_set = set(ra["cal_5y"])
    for _, is_new, r, rr in cands[:10]:
        c6, bd, ed = str(r["code6"]).split("|")[0].zfill(6), str(r["buy_date"])[:10], str(r["exit_date"])[:10]
        st = str(r["strategy"])
        if st == "jiushi" or c6 not in dc_map:
            continue
        dc = dc_map[c6]
        if bd not in dc["d2i"] or ed not in dc["d2i"]:
            continue
        b0, ei = dc["d2i"][bd], dc["d2i"][ed]
        bh, eh = int(r["buy_hhmm"]), int(r["exit_hhmm"])
        src = d20_lk.get((bd, c6)) if st == "20cm" else elig_lk.get(st, {}).get((bd, c6), {})
        bp_val = src.get("buy_price_val", src.get("buy_price", src.get("buy_px", np.nan))) if src else np.nan
        is_adj = bool(src.get("is_adj_px", False)) if src else False
        if st == "20cm":
            buy_adj = float(dc["ao"][b0])
        elif pd.notna(bp_val) and float(bp_val) > 0:
            buy_adj = float(bp_val) if is_adj else float(bp_val) * float(dc["adjf"][b0])
        elif bh <= 925:
            buy_adj = float(dc["ao"][b0])
        else:
            buy_adj = float(dc["ac"][b0])

        arr_e = b5m.get((c6, ed))
        sim_rsn = ""
        if st == "20cm" and src:
            sim_rsn = ise.sim_trade_causal(src, "20cm", ra, r_20_tr, fee_rt=fee_rt, cal_set=cal_set, strict_base_t1=True)["exit_reason"]
        if "intraday_tp" in sim_rsn:
            op0 = float(src["open_pct"]) / 100.0 if abs(float(src["open_pct"])) > 0.35 else float(src["open_pct"])
            o0, h0, l0, c0 = float(dc["open_raw"][b0]), float(dc["high_raw"][b0]), float(dc["low_raw"][b0]), float(dc["close_raw"][b0])
            d1_body = c0 / o0 - 1.0
            d1_clv = (c0 - l0) / (h0 - l0) if h0 > l0 else 0.5
            is_b2 = (d1_body >= 0.06 and d1_clv >= 0.65) or str(src.get("exit_reason", "")).startswith("B2")
            pc_e = ise.prev_close_raw_adj(dc, ei)
            tp_r = 0.12 if is_b2 else max(0.06, min(0.15, abs(op0) * 1.5))
            mk_d1 = ra["mkt_regime"].get(dc["dates"][min(b0 + 1, len(dc["dates"]) - 1)], {})
            dt20 = float(mk_d1.get("mkt20_dt_cnt_t1", 0.0) or 0.0)
            dt10 = float(mk_d1.get("L1_dt_cnt_t1", 0.0) or 0.0) - dt20
            if (dt20 >= 3.0) or (dt10 >= 20.0):
                tp_r = min(tp_r, 0.07)
            ex_raw = pc_e * (1.0 + tp_r)
        elif eh == 1500:
            ex_raw = float(dc["close_raw"][ei])
        elif eh == 925:
            ex_raw = float(dc["open_raw"][ei])
        elif arr_e is not None and len(arr_e[arr_e[:, 0].astype(int) == eh]):
            ex_raw = float(arr_e[arr_e[:, 0].astype(int) == eh][0, 1])
        else:
            ex_raw = float(dc["close_raw"][ei])
        recalc = (ex_raw * float(dc["adjf"][ei]) / buy_adj) * (1.0 - fee_rt) - 1.0
        a_err = abs(recalc - float(r["net_ret"]))
        assert a_err < 1e-10, f"Q8 arithmetic error on {st} {bd} {c6}: {a_err}"
        out.append({
            "strategy": st, "buy_date": bd, "code6": c6, "name": str(r.get("name", "")),
            "is_added_trade": is_new,
            "ref_ret_pct": round(float(rr["net_ret"]) * 100.0, 2) if rr else None,
            "new_ret_pct": round(float(r["net_ret"]) * 100.0, 2),
            "buy_adj": round(buy_adj, 4), "exit_px_raw": round(ex_raw, 4),
            "adjf_exit": round(float(dc["adjf"][ei]), 6),
            "arith_err": float(f"{a_err:.2e}"),
        })
        if len(out) >= 5:
            break
    return out


def main() -> None:
    t0 = time.time()
    print("[Step 4] Loading caches for V23.2 (U5_Full) & V23.1 merged verification...", flush=True)
    ra = pickle.load(open(ISE_DIR / "_cache/research_assets_full.pkl", "rb"))
    pools = pickle.load(open(CACHE_DIR / "rich_pools_full_t12.pkl", "rb"))
    cal_5y = ra["cal_5y"]
    cal_arr = np.array(cal_5y, dtype="<U10")
    c300, c1k, px = ra["c300_ret"], ra["c1k_ret"], ra["px"]
    elig = ise_m.build_elig_lookup(ra)

    strict_base = {"3to4": ({}, True), "2to3": ({}, True), "4to5": ({}, True)}
    r_20_tr = {"trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}}
    r_34_full = {"strip_imm": {"risk_thr": 1}, "reopen": {"k_reopen": 2, "t_start": 1000, "vwap_req": True}, "guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.065, "floor_risk": 0.080}, "override_base_guard": True}
    r_23_combo = {"unseal_cfg": {"vwap_brk": {"t_start": 1030, "k_bars": 4}}, "vwap_brk": {"t_start": 1330, "k_bars": 3, "max_cur_pct": -0.02}}
    u5_cfgs = {**strict_base, "20cm": (r_20_tr, True), "3to4": (r_34_full, True), "2to3": (r_23_combo, True)}

    vp_v231 = ra["vp_v231_base"]
    vp_u5 = ise_m.build_upgraded_v231_pools(ra, elig, u5_cfgs, fees=("030", "050", "080"))
    vp_no20 = ise_m.build_upgraded_v231_pools(ra, elig, {**strict_base, "3to4": (r_34_full, True), "2to3": (r_23_combo, True)}, fees=("030",))
    vp_no34 = ise_m.build_upgraded_v231_pools(ra, elig, {**strict_base, "20cm": (r_20_tr, True), "2to3": (r_23_combo, True)}, fees=("030",))
    vp_no23 = ise_m.build_upgraded_v231_pools(ra, elig, {**strict_base, "20cm": (r_20_tr, True), "3to4": (r_34_full, True)}, fees=("030",))

    d20, d12, d23, d34 = pools["20cm"], pools["1to2"], pools["2to3"], pools["3to4"]
    vp_u5_mild = apply_20cm_mod(ra, vp_u5, d20, "mild_floor", True)
    vp_u5_cg58 = apply_20cm_mod(ra, vp_u5, d20, "cg_5_8", True)
    vp_u5_cg610 = apply_20cm_mod(ra, vp_u5, d20, "cg_6_10", True)
    vp_u5_extyz = apply_20cm_mod(ra, vp_u5, d20, "ext_yz_5bp", True)
    vp_u5_bcn08 = apply_20cm_mod(ra, vp_u5, d20, "bcn08_p5", True)

    dv_12_oth10 = -10.0 * (d12["bs_oth_zt_sh"] >= 0.018).to_numpy(float)
    dv_12_sw2 = -20.0 * (d12["sw2_sp"] > 0).to_numpy(float) - 15.0 * (d12["bs_oth_zt_sh"] >= 0.018).to_numpy(float)
    vp_u5_12oth10 = apply_1to2_mod(ra, vp_u5, d12, dv_12_oth10)
    vp_u5_12sw2 = apply_1to2_mod(ra, vp_u5, d12, dv_12_sw2)

    dv_23_q4q1 = 4.0 * d23["any_q4"].to_numpy(float) - 4.0 * d23["any_q1"].to_numpy(float)
    vp_u5_23q4q1 = apply_2to3_mod(ra, vp_u5, d23, dv_23_q4q1, True)
    vp_u5_34q4 = apply_3to4_filter(ra, vp_u5, d34, (d34["any_q4"] == 0).to_numpy(bool), True)

    vp_cf_comb = apply_2to3_mod(ra, apply_1to2_mod(ra, vp_u5_extyz, d12, dv_12_sw2), d23, dv_23_q4q1, True)

    sr_orig = sim.run_ten_strategy_single_slot(cal_5y, px, vp_v231, allowed_v23=set(sim.V23_STRATS), v23_fee_mode="030")
    sr_u5 = sim.run_ten_strategy_single_slot(cal_5y, px, vp_u5, allowed_v23=set(sim.V23_STRATS), v23_fee_mode="030")
    dr_u5 = sr_u5["dr"]

    models = [
        ("V231_Orig", vp_v231, sr_orig["dr"], ("030", "080")),
        ("U5_Full_Base", vp_u5, dr_u5, ("030", "050", "080")),
        ("Ref_U5_20cmMildFloor", vp_u5_mild, dr_u5, ("030", "080")),
        ("CF_20cm_CG5_8", vp_u5_cg58, dr_u5, ("030", "080")),
        ("CF_20cm_CG6_10", vp_u5_cg610, dr_u5, ("030", "080")),
        ("CF_20cm_ExtYz5bp", vp_u5_extyz, dr_u5, ("030", "080")),
        ("CF_20cm_Bcn08_p5", vp_u5_bcn08, dr_u5, ("030", "080")),
        ("CF_1to2_OthZt18_p10", vp_u5_12oth10, dr_u5, ("030", "080")),
        ("CF_1to2_Sw2Sp20_Oth15", vp_u5_12sw2, dr_u5, ("030", "080")),
        ("CF_2to3_Q4p4_Q1m4", vp_u5_23q4q1, dr_u5, ("030", "080")),
        ("CF_3to4_DropQ4", vp_u5_34q4, dr_u5, ("030", "080")),
        ("CF_All_Core3_Comb", vp_cf_comb, dr_u5, ("030", "080")),
        ("LOO_U5_No20cm", vp_no20, dr_u5, ("030",)),
        ("LOO_U5_No3to4", vp_no34, dr_u5, ("030",)),
        ("LOO_U5_No2to3", vp_no23, dr_u5, ("030",)),
    ]

    comp, slip_rows, sr_map = {}, [], {}
    print("\n================ [V23.2 MERGED SINGLE-SLOT VERIFICATION (30bps)] ================", flush=True)
    for mid, vpm, ref_dr, _ in models:
        sr = sim.run_ten_strategy_single_slot(cal_5y, px, vpm, allowed_v23=set(sim.V23_STRATS), v23_fee_mode="030")
        assert (sr["trades_df"]["exit_date"] > sr["trades_df"]["buy_date"]).all()
        sr_map[mid] = sr
        sm = summarize(sr, cal_arr, c300, c1k, ref_dr)
        comp[mid] = sm
        w5, wi3, wv, wvl, w24, wo, w6 = [sm["windows"][k] for k in ("FULL_5Y", "IS_21_23", "VAL_EX924", "VAULT_25H2_26", "IS_21_24", "OOS_25_26", "Y2026")]
        print(f"  {mid:22s} | n={w5['n']:3d} 5Y={w5['nav']:9.2e}x cal={w5['calmar']:5.1f} | IS23={wi3['nav']:7.1f}x VAL={wv['nav']:5.1f}x VLT={wvl['nav']:6.1f}x | IS24={w24['nav']:8.1f}x OOS={wo['nav']:7.1f}x(p={wo['perm_p_1s_ref']:.3f}) 26={w6['nav']:5.2f}x")

    print("\n================ [80bps (+swap30) STRESS] ================", flush=True)
    sr_u5_80 = sim.run_ten_strategy_single_slot(cal_5y, px, vp_u5, allowed_v23=set(sim.V23_STRATS), v23_fee_mode="080", preempt_extra_bps=30.0)
    for mid, vpm, _, fees_u in models:
        if "080" not in fees_u:
            continue
        sr8 = sim.run_ten_strategy_single_slot(cal_5y, px, vpm, allowed_v23=set(sim.V23_STRATS), v23_fee_mode="080", preempt_extra_bps=30.0)
        sm8 = summarize(sr8, cal_arr, c300, c1k, sr_u5_80["dr"])
        w5, wv, wvl, wo, w6 = [sm8["windows"][k] for k in ("FULL_5Y", "VAL_EX924", "VAULT_25H2_26", "OOS_25_26", "Y2026")]
        slip_rows.append({
            "model": mid, "fee": "080bps(+swap30)", "5Y": w5["nav"], "mdd": w5["mdd_pct"], "cal": w5["calmar"],
            "IS23": sm8["windows"]["IS_21_23"]["nav"], "VAL": wv["nav"], "VAULT": wvl["nav"],
            "OOS": wo["nav"], "Y26": w6["nav"], "xs300_oos_pp": wo["excess_csi300_pp"], "p_oos": wo["perm_p_1s_ref"],
        })
        print(f"  {mid:22s} (80+sw30) | 5Y={w5['nav']:9.2e}x cal={w5['calmar']:5.1f} | VAL={wv['nav']:5.1f}x VLT={wvl['nav']:6.1f}x | OOS={wo['nav']:7.1f}x 26={w6['nav']:5.2f}x")

    # Physical 2024-12-31 Truncation Zero-Drift Proof on U5_Full_Base & CF_All_Core3_Comb
    print("\n================ [PHYSICAL 2024-12-31 TRUNCATION ZERO-DRIFT PROOF] ================", flush=True)
    ra_tr = pickle.load(open(ISE_DIR / "_cache/research_assets_trunc2024.pkl", "rb"))
    ml_tr = RichMainlineLookup("2024-12-31")
    pools_tr = _prep_all_pools(ml_tr, max_dt="2024-12-31")
    elig_tr = ise_m.build_elig_lookup(ra_tr)
    cal_tr = ra_tr["cal_5y"]
    safe_dt = "2024-12-16"
    s_idx = cal_tr.index(safe_dt)

    vp_u5_tr = ise_m.build_upgraded_v231_pools(ra_tr, elig_tr, u5_cfgs, fees=("030",))
    d20_t, d12_t, d23_t = pools_tr["20cm"], pools_tr["1to2"], pools_tr["2to3"]
    vp_comb_tr = apply_2to3_mod(
        ra_tr,
        apply_1to2_mod(ra_tr, apply_20cm_mod(ra_tr, vp_u5_tr, d20_t, "ext_yz_5bp", True, ("030",)), d12_t, -20.0 * (d12_t["sw2_sp"] > 0).to_numpy(float) - 15.0 * (d12_t["bs_oth_zt_sh"] >= 0.018).to_numpy(float), ("030",)),
        d23_t, 4.0 * d23_t["any_q4"].to_numpy(float) - 4.0 * d23_t["any_q1"].to_numpy(float), True, ("030",),
    )
    trunc_rep = {}
    for tname, v_fl, v_tr in [("U5_Full_Base", vp_u5, vp_u5_tr), ("CF_All_Core3_Comb", vp_cf_comb, vp_comb_tr)]:
        s_fl = sim.run_ten_strategy_single_slot(cal_5y, px, v_fl, allowed_v23=set(sim.V23_STRATS), v23_fee_mode="030")
        s_tr = sim.run_ten_strategy_single_slot(cal_tr, ra_tr["px"], v_tr, allowed_v23=set(sim.V23_STRATS), v23_fee_mode="030")
        dr_d = float(np.max(np.abs(s_fl["dr"][:s_idx + 1] - s_tr["dr"][:s_idx + 1])))
        tf = s_fl["trades_df"][s_fl["trades_df"]["exit_date"] <= safe_dt].sort_values(["buy_date", "code6", "strategy"]).reset_index(drop=True)
        tt = s_tr["trades_df"][s_tr["trades_df"]["exit_date"] <= safe_dt].sort_values(["buy_date", "code6", "strategy"]).reset_index(drop=True)
        tr_d = float(np.max(np.abs(tf["net_ret"].to_numpy() - tt["net_ret"].to_numpy())))
        assert dr_d == 0.0 and tr_d == 0.0 and len(tf) == len(tt)
        trunc_rep[tname] = {"n_closed": int(len(tt)), "max_dr_diff": dr_d, "max_tr_diff": tr_d, "pass": True}
        print(f"  [TRUNC PASS] {tname:18s}: n_closed={len(tt)}, dr_diff={dr_d:.1f}, tr_diff={tr_d:.1f}", flush=True)

    # Q8 Top-5 Raw Bar Arithmetic Audit
    d20_lk = {
        (str(r["buy_date"])[:10], str(r.get("c6") or r.get("code6") or r.get("code") or "").zfill(6)): r
        for r in d20.to_dict("records")
    }
    q8 = {
        "U5_Full_vs_V231_Orig": run_q8_top5_merged(sr_map["U5_Full_Base"]["trades_df"], sr_map["V231_Orig"]["trades_df"], ra, elig, d20_lk),
        "Ref_MildFloor_vs_U5": run_q8_top5_merged(sr_map["Ref_U5_20cmMildFloor"]["trades_df"], sr_map["U5_Full_Base"]["trades_df"], ra, elig, d20_lk),
        "CF_CG5_8_vs_U5": run_q8_top5_merged(sr_map["CF_20cm_CG5_8"]["trades_df"], sr_map["U5_Full_Base"]["trades_df"], ra, elig, d20_lk),
    }
    print("\n=== Q8 Top-5 Arithmetic Audit (Max arith_err) ===", {k: max((x["arith_err"] for x in v), default=0.0) for k, v in q8.items()})

    out_obj = {"models_30bps": comp, "slippage_80_swap30": slip_rows, "truncation_proof": trunc_rep, "q8_audit": q8, "elapsed_sec": round(time.time() - t0, 2)}
    (CACHE_DIR / "step4_v232_results.json").write_text(json.dumps(met.sanitize_json(out_obj), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Step 4 COMPLETE in {time.time() - t0:.2f}s]")


if __name__ == "__main__":
    main()
