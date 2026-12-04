#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
stage3_forensic_audit.py
Stage 3 Ruthless Anti-Overfitting Audit:
  1. Exact Collision-Swap Forensic Ledger (IS + OOS + VAULT) & Direct Swap vs Slot Timing-Shift Decomposition
  2. Full 4to5 5Y collision check (why A1a/b/c == 0 swaps)
  3. Threshold & Shrinkage Perturbation (3to4 cutoff 99..104; 20cm cutoff 82..86; EB m in {5,10,15,20})
  4. Paired permutation p-value on daily log-returns AND direct collision-day swap deltas
  5. Uncensored elig_pools sensitivity test (removing standalone per-strategy single-slot censoring)
  6. Q8 Top-5 extreme trade raw price verification & invariant checks
Zero yfinance (D12). Read-only on upstream assets.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import math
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
DEEP_DIR = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"
TEN_DIR = SIM / "backtests_astock/rd_human_opt_20261203/ten_strategy_fusion_pk"

for _p in (OUT_DIR, DEEP_DIR, TEN_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _metrics_lib as met  # noqa: E402
import _sim_engine as sim  # noqa: E402
import intraday_sell_engine as ise  # noqa: E402
import step3_v231_merged_verification as s3_deep  # noqa: E402
import stage2_sorting_experiments as s2  # noqa: E402
import stage0_parity_and_audit as s0  # noqa: E402


def build_swap_ledger(
    base_df: pd.DataFrame, cand_df: pd.DataFrame, vp: dict[str, Any]
) -> dict[str, Any]:
    """
    Forensic comparison of every trade where `cand_df` differs from `base_df`:
    Classifies each trade difference as:
      - DIRECT_COLLISION_SWAP: both base and cand had a candidate on the SAME buy_date (different choice!)
      - TIMING_SHIFT_ADD / TIMING_SHIFT_DROP: trade added or dropped only because an earlier trade's hold_days changed slot availability!
    """
    blk = vp["pools_by_fee"]["030"]
    all_p = pd.concat([blk["pool6"], blk["ut_df"], blk["ep45"], blk["fangong"]], ignore_index=True)
    all_p["is_untrig"] = all_p["is_untrig"].fillna(False).astype(bool)
    cands_by_dt: dict[str, list[dict[str, Any]]] = {}
    for r in all_p.to_dict("records"):
        cands_by_dt.setdefault(str(r["buy_date"])[:10], []).append(r)

    b_map = {(str(r["buy_date"]), str(r["code6"]), str(r["strategy"])): r for r in base_df.to_dict("records")}
    c_map = {(str(r["buy_date"]), str(r["code6"]), str(r["strategy"])): r for r in cand_df.to_dict("records")}

    b_by_dt = {str(r["buy_date"]): r for r in base_df.to_dict("records")}
    c_by_dt = {str(r["buy_date"]): r for r in cand_df.to_dict("records")}

    all_dts = sorted(set(b_by_dt.keys()) | set(c_by_dt.keys()))
    direct_swaps = []
    timing_adds = []
    timing_drops = []

    for dt in all_dts:
        rb = b_by_dt.get(dt)
        rc = c_by_dt.get(dt)
        if rb is not None and rc is not None:
            if (rb["strategy"], rb["code6"]) == (rc["strategy"], rc["code6"]):
                continue
            direct_swaps.append({
                "date": dt,
                "win": "OOS" if dt >= "2025-01-01" else "IS",
                "in_vault": dt >= "2025-07-01",
                "type": "DIRECT_COLLISION_SWAP",
                "base_strat": rb["strategy"], "base_tier": rb.get("tier", ""), "base_code": rb["code6"], "base_name": rb.get("name", ""),
                "base_score": round(float(rb["score"]), 1), "base_bh": int(rb["buy_hhmm"]), "base_hold": int(rb["hold_days"]),
                "base_ret_pct": round(float(rb["net_ret"]) * 100.0, 2),
                "cand_strat": rc["strategy"], "cand_tier": rc.get("tier", ""), "cand_code": rc["code6"], "cand_name": rc.get("name", ""),
                "cand_score": round(float(rc["score"]), 1), "cand_bh": int(rc["buy_hhmm"]), "cand_hold": int(rc["hold_days"]),
                "cand_ret_pct": round(float(rc["net_ret"]) * 100.0, 2),
                "delta_pp": round((float(rc["net_ret"]) - float(rb["net_ret"])) * 100.0, 2),
                "log_delta": round(math.log(max(1e-6, 1.0 + float(rc["net_ret"]))) - math.log(max(1e-6, 1.0 + float(rb["net_ret"]))), 6),
            })
        elif rc is not None and rb is None:
            timing_adds.append({
                "date": dt, "win": "OOS" if dt >= "2025-01-01" else "IS", "in_vault": dt >= "2025-07-01",
                "type": "TIMING_SHIFT_ADD",
                "cand_strat": rc["strategy"], "cand_code": rc["code6"], "cand_name": rc.get("name", ""),
                "cand_score": round(float(rc["score"]), 1), "cand_ret_pct": round(float(rc["net_ret"]) * 100.0, 2),
                "log_delta": round(math.log(max(1e-6, 1.0 + float(rc["net_ret"]))), 6),
            })
        elif rb is not None and rc is None:
            timing_drops.append({
                "date": dt, "win": "OOS" if dt >= "2025-01-01" else "IS", "in_vault": dt >= "2025-07-01",
                "type": "TIMING_SHIFT_DROP",
                "base_strat": rb["strategy"], "base_code": rb["code6"], "base_name": rb.get("name", ""),
                "base_score": round(float(rb["score"]), 1), "base_ret_pct": round(float(rb["net_ret"]) * 100.0, 2),
                "log_delta": round(-math.log(max(1e-6, 1.0 + float(rb["net_ret"]))), 6),
            })

    def _decomp(sub_w: str) -> dict[str, Any]:
        ds = [x for x in direct_swaps if (sub_w == "FULL" or x["win"] == sub_w or (sub_w == "VAULT" and x["in_vault"]))]
        ta = [x for x in timing_adds if (sub_w == "FULL" or x["win"] == sub_w or (sub_w == "VAULT" and x["in_vault"]))]
        td = [x for x in timing_drops if (sub_w == "FULL" or x["win"] == sub_w or (sub_w == "VAULT" and x["in_vault"]))]
        ld_direct = sum(x["log_delta"] for x in ds)
        ld_timing = sum(x["log_delta"] for x in ta) + sum(x["log_delta"] for x in td)
        # Paired permutation p-value on direct swap deltas
        if len(ds) >= 2:
            arr_d = np.array([x["log_delta"] for x in ds], dtype=float)
            obs = float(np.sum(arr_d))
            rng = np.random.default_rng(20261203)
            signs = rng.choice([-1.0, 1.0], size=(2000, len(arr_d)))
            p_swap = float((np.sum(signs @ arr_d >= obs - 1e-12) + 1) / 2001)
        else:
            p_swap = 0.5
        return {
            "n_direct_swaps": len(ds), "n_timing_adds": len(ta), "n_timing_drops": len(td),
            "direct_mult": round(math.exp(ld_direct), 4),
            "timing_mult": round(math.exp(ld_timing), 4),
            "direct_wins": sum(1 for x in ds if x["delta_pp"] > 0),
            "swap_perm_p_1s": round(p_swap, 4),
        }

    return {
        "direct_swaps": direct_swaps,
        "timing_adds": timing_adds,
        "timing_drops": timing_drops,
        "decomp": {w: _decomp(w) for w in ("FULL", "IS", "OOS", "VAULT")},
    }


def build_uncensored_vp(c_assets: dict[str, Any], vp_v232: dict[str, Any]) -> dict[str, Any]:
    """
    Build an UNCENSORED daily top-1 pool from `c_assets["elig_pools"]` (simulating every eligible
    signal in `elig_pools` with V23.2 intraday sell rules, WITHOUT pre-filtering by standalone
    strategy single-slot!), merged with `ut_df` / `ep45` / `fangong`.
    Used strictly as an anti-artifact sensitivity check.
    """
    cal_5y = c_assets["cal_5y"]
    cal_set = set(cal_5y)
    elig_lk = s3_deep.build_elig_lookup(c_assets)

    pools_by_fee = {}
    for fm in ("030", "080"):
        fee_rt = float(fm) / 10000.0
        b_blk = vp_v232["pools_by_fee"][fm]
        p6_orig = b_blk["pool6"].copy()
        ut_df = b_blk["ut_df"].copy()
        ep45 = b_blk["ep45"].copy()
        fg_df = b_blk["fangong"].copy()

        # Keep exact V23.2 pool6 keys to guarantee exact return parity where keys match
        p6_map = {(str(r["strategy"]), str(r["buy_date"])[:10], str(r["code6"]).zfill(6)): r for r in p6_orig.to_dict("records")}

        parts = []
        for st in ["3to4", "high", "pry", "2to3", "1to2", "20cm"]:
            ep = c_assets["elig_pools"][st].copy()
            if st == "20cm":
                thr20 = np.where(ep["buy_date"] < "2023-01-03", 82.0, 80.0)
                ep = ep[(ep["score_v231"] + ep["delta_thm"]) >= thr20].copy()
            ep["c6"] = ep["c6"].astype(str).str.zfill(6)
            ep["sc"] = ep["score_v231"].astype(float)
            # Keep top-1 per buy_date (matching live top-1 signal per strategy per day)
            ep = ep.sort_values(["buy_date", "sc", "c6"], ascending=[True, False, True], kind="mergesort")
            ep_top1 = ep.groupby("buy_date", as_index=False).first()

            rcfg, s_t1 = s0.V232_STRAT_CFGS.get(st, (None, False))
            rows = []
            seen_dts = set()
            for r in ep_top1.to_dict("records"):
                bd = str(r["buy_date"])[:10]
                c6 = r["c6"]
                seen_dts.add(bd)
                if (st, bd, c6) in p6_map:
                    rows.append(dict(p6_map[(st, bd, c6)]))
                    continue
                # If an untriggered wait already existed on this day (e.g., 1to2 higher-ranked stock), preserve ut_df priority
                if st in ("3to4", "high", "1to2") and bd in set(ut_df[ut_df["strategy"] == st]["buy_date"]):
                    continue
                res = ise.sim_trade_causal(r, st, c_assets, rcfg, fee_rt=fee_rt, cal_set=cal_set, strict_base_t1=s_t1)
                sc_v = float(r["sc"])
                if st == "20cm":
                    tr_s = "20cm_S(>=82)"
                elif st == "3to4":
                    tr_s = "3to4_S(>=102)" if sc_v >= 102.0 else "3to4_A(90-101)"
                elif st == "2to3":
                    tr_s = "2to3_S(>=96)" if sc_v >= 96.0 else "2to3_A(90-95)"
                elif st == "high":
                    tr_s = "high_S(>=96)" if sc_v >= 96.0 else "high_A(88-95)"
                elif st == "1to2":
                    tr_s = "1to2_S(>=340)" if sc_v >= 340.0 else "1to2_A(304.8-339.9)"
                elif st == "pry":
                    tr_s = "pry_S(>=175)" if sc_v >= 175.0 else "pry_A(165-174)"
                else:
                    tr_s = st
                res["tier"] = tr_s
                res["score"] = sc_v
                res["is_untrig"] = False
                rows.append(res)

            # Also keep any rescued p6_orig rows (e.g. pry P2 rescue) not in elig_pools
            for (kst, kbd, kc6), r_p6 in p6_map.items():
                if kst == st and kbd not in seen_dts:
                    rows.append(dict(r_p6))
            parts.append(pd.DataFrame(rows))

        pools_by_fee[fm] = {
            "pool6": pd.concat(parts, ignore_index=True),
            "ut_df": ut_df, "ep45": ep45, "fangong": fg_df,
        }
    return {"cal_5y": cal_5y, "pools_by_fee": pools_by_fee}


def main() -> None:
    t0 = time.time()
    c_full = pickle.load(open(DEEP_DIR / "_cache/research_assets_full.pkl", "rb"))
    vp_full = pickle.load(open(CACHE_DIR / "vp_v232_full.pkl", "rb"))
    trades_030 = pickle.load(open(CACHE_DIR / "stage2_trades_030.pkl", "rb"))
    cal_5y = c_full["cal_5y"]
    cal_arr = np.array(cal_5y, dtype="<U10")
    c300, c1k = c_full["c300_ret"], c_full["c1k_ret"]
    px_full = c_full["px"]

    base_df = trades_030["00_V232_Base"]

    # 1. Inspect ALL 37 4to5 signals across FULL_5Y (why A1a/b/c == 0 swaps!)
    print("================ 1. ALL 37 4to5 SIGNALS ACROSS FULL_5Y ================")
    ep45 = vp_full["pools_by_fee"]["030"]["ep45"]
    blk = vp_full["pools_by_fee"]["030"]
    all_cands_df = pd.concat([blk["pool6"], blk["ut_df"], blk["fangong"]], ignore_index=True)
    b_dts = set(zip(base_df["buy_date"], base_df["code6"]))
    n_oos_coll_45 = 0
    for r in ep45.itertuples(index=False):
        in_base = (r.buy_date, r.code6) in b_dts
        other = all_cands_df[all_cands_df["buy_date"] == r.buy_date]
        other_s = ", ".join(f"{o.strategy}({o.tier},sc={o.score:.0f},bh={o.buy_hhmm})" for o in other.itertuples(index=False))
        if r.buy_date >= "2025-01-01":
            # Check if slot was open or occupied in base
            w_row = base_df[base_df["buy_date"] == r.buy_date]
            w_st = w_row["strategy"].iloc[0] if not w_row.empty else "OCCUPIED"
            if not in_base and w_st != "OCCUPIED":
                n_oos_coll_45 += 1
            print(f"  OOS {r.buy_date} {r.code6} {r.name:6s} sc={r.score:5.1f} ret={r.net_ret*100:+6.2f}% | taken={in_base} | day_winner={w_st:6s} | other=[{other_s}]")
    print(f"  Total OOS empty-slot collisions lost by 4to5: {n_oos_coll_45}")

    # 2. Collision-Swap Forensic Ledger for Key Variants
    print("\n================ 2. COLLISION-SWAP FORENSIC LEDGER & TIMING DECOMPOSITION ================")
    audit_ids = ["A3b_Tier1_3to4_100", "A2a_DirectBuy_20cmHi84", "A4a_Full_IS_EB10_Arith", "B1_Causal_DirectBuy_m10", "B2_Causal_Full8_m10"]
    ledgers = {}
    for eid in audit_ids:
        lg = build_swap_ledger(base_df, trades_030[eid], vp_full)
        ledgers[eid] = lg
        dc = lg["decomp"]
        print(f"\n--- {eid} ---")
        for wn in ("FULL", "IS", "OOS", "VAULT"):
            d = dc[wn]
            print(f"  {wn:5s}: direct_swaps={d['n_direct_swaps']:2d} (wins={d['direct_wins']:2d}, mult={d['direct_mult']:.4f}x, swap_p={d['swap_perm_p_1s']:.4f}) | timing_shift(add={d['n_timing_adds']:2d},drop={d['n_timing_drops']:2d}, mult={d['timing_mult']:.4f}x)")
        print("  Direct swaps (all):")
        for sw in lg["direct_swaps"]:
            print(
                f"    [{sw['win']:3s}] {sw['date']}: BASE {sw['base_strat']}({sw['base_code']},sc={sw['base_score']},bh={sw['base_bh']},ret={sw['base_ret_pct']:+.2f}%) "
                f"-> NEW {sw['cand_strat']}({sw['cand_code']},sc={sw['cand_score']},bh={sw['cand_bh']},ret={sw['cand_ret_pct']:+.2f}%) | delta={sw['delta_pp']:+.2f}pp"
            )

    # 3. Threshold & Shrinkage Perturbation Audits
    print("\n================ 3. THRESHOLD & SHRINKAGE PERTURBATION AUDITS ================")
    sr_base = s2.run_sorted_single_slot(cal_5y, px_full, vp_full, s2.v232_native_key, fee_mode="030")
    dr_base = sr_base["dr"]

    # 3a. 3to4 Tier-1 threshold sweep {98, 99, 100, 101, 102(base), 103, 104}
    print("\n[3a. 3to4 Tier-1 S-grade Cutoff Perturbation (98..104)]:")
    pert_34 = []
    for thr in [98.0, 99.0, 100.0, 101.0, 102.0, 103.0, 104.0]:
        def _rk_t34(r, dt, m, th=thr):
            st, bh, sc = r["strategy"], int(r["buy_hhmm"]), float(r["score"])
            if st == "4to5":
                return (1, 7.0, 0.0, bh, str(r["code6"]))
            if st == "jiushi":
                return (2, 8.0, 0.0, bh, str(r["code6"]))
            is_s = (st == "3to4" and sc >= th) or (st == "high" and sc >= 96.0)
            phase = 0 if (bh == 925 or is_s) else 1
            return (0, phase, float(s2.V232_STRAT_PRIO[st]), -sc, bh, str(r["code6"]))
        sr_p = s2.run_sorted_single_slot(cal_5y, px_full, vp_full, _rk_t34, fee_mode="030")
        ev = s2.eval_full_suite(sr_p, cal_arr, c300, c1k, dr_base)
        w5, wi, wo, wv = ev["windows"]["FULL_5Y"], ev["windows"]["IS_21_24"], ev["windows"]["OOS_25_26"], ev["windows"]["VAULT_25H2_26"]
        pert_34.append({"thr": thr, "5Y": w5["nav"], "IS": wi["nav"], "OOS": wo["nav"], "VAULT": wv["nav"], "p_oos": wo["perm_p_1s_base"]})
        print(f"  3to4_S>={thr:5.1f} | 5Y={w5['nav']:10.3e}x | IS={wi['nav']:9.1f}x | OOS={wo['nav']:8.1f}x (p={wo['perm_p_1s_base']:.3f}) | VLT={wv['nav']:7.1f}x")

    # 3b. 20cm A2a cutoff perturbation {82, 83, 84, 85, 86}
    print("\n[3b. A2a Direct-Buy 20cm Cutoff Perturbation (82..86)]:")
    pert_20 = []
    for thr in [82.0, 83.0, 84.0, 85.0, 86.0]:
        def _rk_20(r, dt, m, th=thr):
            k0 = s2.v232_native_key(r)
            if k0[0] == 0 and k0[1] == 0:
                st, sc, tier = r["strategy"], float(r["score"]), str(r.get("tier", ""))
                if tier in ("3to4_S(>=102)", "high_S(>=96)"):
                    return k0
                if st == "2to3" and sc >= 96.0: sub_p = 2.1
                elif st == "20cm" and sc >= th: sub_p = 2.2
                elif st == "pry" and sc >= 175.0: sub_p = 2.3
                elif st == "3to4": sub_p = 2.4
                elif st == "2to3": sub_p = 2.5
                elif st == "high": sub_p = 2.6
                elif st == "pry": sub_p = 2.7
                elif st == "1to2": sub_p = 2.8
                elif st == "20cm": sub_p = 2.9
                else: sub_p = 3.0
                return (0, 0, sub_p, -sc, int(r["buy_hhmm"]), str(r["code6"]))
            return k0
        sr_p = s2.run_sorted_single_slot(cal_5y, px_full, vp_full, _rk_20, fee_mode="030")
        ev = s2.eval_full_suite(sr_p, cal_arr, c300, c1k, dr_base)
        w5, wi, wo, wv = ev["windows"]["FULL_5Y"], ev["windows"]["IS_21_24"], ev["windows"]["OOS_25_26"], ev["windows"]["VAULT_25H2_26"]
        pert_20.append({"thr": thr, "5Y": w5["nav"], "IS": wi["nav"], "OOS": wo["nav"], "VAULT": wv["nav"]})
        print(f"  20cm>={thr:4.1f} | 5Y={w5['nav']:10.3e}x | IS={wi['nav']:9.1f}x | OOS={wo['nav']:8.1f}x | VLT={wv['nav']:7.1f}x")

    # 3c. Family B Shrinkage m in {5, 10, 15, 20} and min_hist in {0, 5}
    print("\n[3c. Family B Causal Forward-Mirror Shrinkage Perturbation (m in {5, 10, 15, 20})]:")
    arith_map, geom_map = s2.compute_is_cell_ladders(vp_full, cal_5y)
    specs = {sp["id"]: sp for sp in s2.build_variant_specs(arith_map, geom_map)}
    pert_fb = []
    for fam_id in ("B1_Causal_DirectBuy_m10", "B2_Causal_Full8_m10"):
        sp = specs[fam_id]
        for eb_m in [5.0, 10.0, 15.0, 20.0]:
            for mh in [0, 5]:
                mcfg = {"eb_m": eb_m, "use_geom": False, "min_hist": mh}
                sr_p = s2.run_sorted_single_slot(cal_5y, px_full, vp_full, sp["fn"], fee_mode="030", mirror_cfg=mcfg)
                ev = s2.eval_full_suite(sr_p, cal_arr, c300, c1k, dr_base)
                w5, wi, wo, wv = ev["windows"]["FULL_5Y"], ev["windows"]["IS_21_24"], ev["windows"]["OOS_25_26"], ev["windows"]["VAULT_25H2_26"]
                pert_fb.append({"id": fam_id, "eb_m": eb_m, "min_hist": mh, "5Y": w5["nav"], "IS": wi["nav"], "OOS": wo["nav"], "VAULT": wv["nav"]})
                print(f"  {fam_id:24s} m={eb_m:4.1f} mh={mh} | 5Y={w5['nav']:10.3e}x | IS={wi['nav']:9.1f}x | OOS={wo['nav']:8.1f}x | VLT={wv['nav']:7.1f}x")

    # 4. Uncensored elig_pools Sensitivity Check
    print("\n================ 4. UNCENSORED elig_pools SENSITIVITY CHECK (30bps) ================")
    vp_unc = build_uncensored_vp(c_full, vp_full)
    sr_unc_base = s2.run_sorted_single_slot(cal_5y, px_full, vp_unc, s2.v232_native_key, fee_mode="030")
    dr_unc_base = sr_unc_base["dr"]
    unc_res = {}
    for eid in ["00_V232_Base", "A1b_4to5Hi120_Over2to3A", "A2a_DirectBuy_20cmHi84", "A3b_Tier1_3to4_100", "A4a_Full_IS_EB10_Arith", "B1_Causal_DirectBuy_m10", "B2_Causal_Full8_m10"]:
        sp = specs[eid]
        sr_u = s2.run_sorted_single_slot(cal_5y, px_full, vp_unc, sp["fn"], fee_mode="030", mirror_cfg=sp["mirror_cfg"], override_tier1_s_set=sp["t1_set"])
        ev = s2.eval_full_suite(sr_u, cal_arr, c300, c1k, dr_unc_base)
        unc_res[eid] = ev
        w5, wi, wo, wv = ev["windows"]["FULL_5Y"], ev["windows"]["IS_21_24"], ev["windows"]["OOS_25_26"], ev["windows"]["VAULT_25H2_26"]
        print(f"  UNC_{eid:24s} | n={w5['n']:3d} 5Y={w5['nav']:10.3e}x | IS={wi['nav']:9.1f}x | OOS={wo['nav']:8.1f}x (p={wo['perm_p_1s_base']:.3f}) | VLT={wv['nav']:7.1f}x")

    # 5. Q8 Top-5 Extreme Trade Raw-Price Verification on V23.2 Baseline & A3b
    print("\n================ 5. Q8 TOP-5 EXTREME TRADE RAW-PRICE VERIFICATION ================")
    top5 = base_df.sort_values("net_ret", ascending=False).head(5)
    q8_rows = []
    for r in top5.itertuples(index=False):
        c6 = str(r.code6).zfill(6)
        bd = str(r.buy_date)[:10]
        ed = str(r.exit_date)[:10]
        dc = c_full["daily_by_code"].get(c6)
        b0 = dc["d2i"][bd]
        ei = dc["d2i"][ed]
        eh = int(r.exit_hhmm)
        bh = int(r.buy_hhmm)
        ep_lk = s3_deep.build_elig_lookup(c_full).get(r.strategy, {}).get((bd, c6), {})
        bp_val = ep_lk.get("buy_price_val", ep_lk.get("buy_price", ep_lk.get("buy_px", np.nan)))
        is_adj_px = bool(ep_lk.get("is_adj_px", False))
        if r.strategy == "20cm":
            buy_adj = float(dc["ao"][b0])
        elif pd.notna(bp_val) and float(bp_val) > 0:
            buy_adj = float(bp_val) if is_adj_px else float(bp_val) * float(dc["adjf"][b0])
        elif bh <= 925:
            buy_adj = float(dc["ao"][b0])
        else:
            buy_adj = float(dc["ac"][b0])
        arr_ex = c_full["b5m"].get((c6, ed))
        if eh == 1500:
            ex_px_raw = float(dc["close_raw"][ei])
        elif eh == 925:
            ex_px_raw = float(dc["open_raw"][ei])
        elif arr_ex is not None:
            m_bar = arr_ex[arr_ex[:, 0].astype(int) == eh]
            ex_px_raw = float(m_bar[0, 1]) if len(m_bar) else float(dc["close_raw"][ei])
        else:
            ex_px_raw = float(dc["close_raw"][ei])
        recalc = (ex_px_raw * float(dc["adjf"][ei]) / buy_adj) * 0.9970 - 1.0
        err = abs(recalc - float(r.net_ret))
        q8_rows.append({
            "buy_date": bd, "exit_date": ed, "exit_hhmm": eh, "strategy": r.strategy,
            "code6": c6, "name": r.name, "net_ret_pct": round(float(r.net_ret) * 100.0, 2),
            "recalc_pct": round(recalc * 100.0, 2), "arith_err": float(f"{err:.2e}"),
        })
        print(f"  {bd}->{ed} {r.strategy:4s} {c6} {r.name:6s} | ret={r.net_ret*100:+6.2f}% | recalc={recalc*100:+6.2f}% | err={err:.2e}")

    out_audit = {
        "swap_ledgers": ledgers,
        "pert_3to4_cutoff": pert_34,
        "pert_20cm_cutoff": pert_20,
        "pert_family_b": pert_fb,
        "uncensored_sensitivity": unc_res,
        "q8_top5_verify": q8_rows,
    }
    (CACHE_DIR / "stage3_forensic_audit.json").write_text(
        json.dumps(met.sanitize_json(out_audit), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[Stage 3 COMPLETE in {time.time() - t0:.2f}s]")


if __name__ == "__main__":
    main()
