#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_dir2_multislot_and_summary.py — Direction 2 Multi-Slot Panorama + Master Summary Assembly:
  - Experiment D (zero entry-criteria relaxation, strictly capturing V22's 178 cross-day + 54 same-day collisions):
      * D0: Single Slot 100% (n=276)
      * D1: Dual Fixed 50% + 50%
      * D2: Dual Primary-Secondary Fixed 60% + 40%
      * D3: Dual Primary-Secondary Fixed 70% + 30%
      * D4: Tri-Slot Fixed 33.33% + 33.33% + 33.33%
      * D5: Conditional Dual-Slot (60/40 and 70/30; Slot 1 Core High Tier: 3to4/high/pry/2to3/4to5>=120;
            Slot 0 condition variants: PassD0, PassD0_And_ProfOrZT_T1, PassD0_Or_D0ZT5m)
      * Bonus Cross-Checks: D1/D2/D3 + RD052(3to4/pry/4to5 ZT) and D1/D2 + B4(pry 150-164)
  - Evaluated under BOTH:
      1) Fixed-Weight Daily-Rebalanced MTM (RD053 SSOT convention)
      2) Strict Cash-Conserving Non-Rebalanced Real Account Ledger
  - Full 7 D15 windows + Ex-Top5 MTM + 60-Month & 20-Quarter positive rates + 050bps stress + 2024-12-31 physical truncation proof
  - Merges Dir 1 + Dir 2 into `broad_win_expansion_summary.json`!
Zero yfinance (D12). Read-only on production scripts/caches.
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

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
if CUR_DIR not in sys.path:
    sys.path.insert(0, CUR_DIR)

import _broad_win_common as bw  # noqa: E402
import _p5_engine as p5  # noqa: E402
import _v22_engine as v22  # noqa: E402

OUT_DIR = bw.OUT_DIR
os.makedirs(OUT_DIR, exist_ok=True)


def run_truncation_proof_dir2(zt_lu: dict, f5_zt_hhmm: dict) -> dict:
    """Physical 2024-12-31 truncation zero-leakage proof across D0..D5."""
    print("[Dir2 Truncation] Rebuilding strictly <= 2024-12-31 caches ...", flush=True)
    import step2_truncation_proof as trp
    with open(f"{bw.RD038}/_cache/rd038_master_cache.pkl", "rb") as f:
        cache_full = pickle.load(f)
    reg_trunc = trp.s0.build_regime_table(end_cutoff="2024-12-31")
    reg2_trunc = v22.cm49.build_2d_states(reg_trunc, y_cut=42.0, x_sh=20.0, x_dp=42.0).set_index("trade_date")
    cache_trunc = trp.build_trunc_master_cache(cache_full)
    c_p2_tr = v22.apply_v22_modifications(cache_trunc, reg2_trunc, use_p2=True, use_dirA=False)
    with open(f"{bw.P3}/_cache/v22_dirb_ledgers_trunc2024.pkl", "rb") as f:
        raw45_tr = pickle.load(f)["ledgers"]["SJ114_E4_DtDefer"]["raw"].copy()
    mp_tr = p5.build_p5_master_pool(c_p2_tr, raw45_tr, fee_mode="030", use_pass_top1=False)

    assets = p5.load_p5_raw_assets()
    c_p2_fu = assets["c_p2"]
    mp_fu = p5.build_p5_master_pool(c_p2_fu, assets["raw_4to5"], fee_mode="030", use_pass_top1=False)

    rk = bw.base_v22_rank_fn()
    zt_tr = {k: v for k, v in zt_lu.items() if k[1] <= "2024-12-31"}
    f5_tr = {k: v for k, v in f5_zt_hhmm.items() if k[1] <= "2024-12-31"}

    checks = [
        ("D1_50_50", [0.5, 0.5], False, "none"),
        ("D2_60_40", [0.6, 0.4], False, "none"),
        ("D3_70_30", [0.7, 0.3], False, "none"),
        ("D4_33_33_33", [1.0/3.0, 1.0/3.0, 1.0/3.0], False, "none"),
        ("D5_60_40_PassD0", [0.6, 0.4], True, "passed_d0"),
        ("D5_70_30_PassD0_ProfZT", [0.7, 0.3], True, "passed_d0_and_prof_or_zt"),
        ("D5_60_40_PassD0_Or_D0ZT", [0.6, 0.4], True, "passed_d0_or_d0_zt5m"),
    ]
    proofs = {}
    for nm, ws, core_o, s0g in checks:
        sf = bw.run_multislot_fixed_rebal(mp_fu, rk, c_p2_fu["cal_5y"], ws, allow_untrig=True, slot1_core_only=core_o, slot0_gate=s0g, zt_lu=zt_lu, f5_zt_hhmm=f5_zt_hhmm)
        st = bw.run_multislot_fixed_rebal(mp_tr, rk, c_p2_tr["cal_5y"], ws, allow_untrig=True, slot1_core_only=core_o, slot0_gate=s0g, zt_lu=zt_tr, f5_zt_hhmm=f5_tr)
        df_f = sf["trades_df"][sf["trades_df"]["exit_date"] <= "2024-12-31"].sort_values(["buy_date", "slot_idx", "code"]).reset_index(drop=True)
        df_t = st["trades_df"][st["trades_df"]["exit_date"] <= "2024-12-31"].sort_values(["buy_date", "slot_idx", "code"]).reset_index(drop=True)
        assert len(df_f) == len(df_t), f"Trunc count mismatch {nm}: {len(df_f)} vs {len(df_t)}"
        assert list(zip(df_f["buy_date"], df_f["slot_idx"], df_f["code"], df_f["strategy"])) == list(zip(df_t["buy_date"], df_t["slot_idx"], df_t["code"], df_t["strategy"]))
        ret_d = float(np.max(np.abs(df_f["net_ret"].to_numpy(float) - df_t["net_ret"].to_numpy(float))))
        last_ex = str(df_f["exit_date"].max())
        pos_c = [i for i, d in enumerate(c_p2_tr["cal_5y"]) if d <= last_ex]
        mtm_d = float(np.max(np.abs(sf["dr_5y"][pos_c] - st["dr_5y"][pos_c])))
        assert ret_d == 0.0 and mtm_d == 0.0, f"Leakage on {nm}: ret={ret_d}, mtm={mtm_d}"
        proofs[nm] = {"n_le_2024": int(len(df_f)), "max_ret_diff": ret_d, "max_mtm_diff": mtm_d, "pass": True}
        print(f"  TRUNC {nm:25s}: n={proofs[nm]['n_le_2024']}, max_diff=0.0 [PASS]", flush=True)
    return proofs


def main():
    t0 = time.time()
    print("[Dir 2] Loading assets & ZT lookups ...", flush=True)
    assets = p5.load_p5_raw_assets()
    c_p2 = assets["c_p2"]
    c_base = assets["cache_base"]
    raw_4to5 = assets["raw_4to5"]
    cal_5y = c_p2["cal_5y"]
    idx_5y = {d: i for i, d in enumerate(cal_5y)}

    mp_030 = p5.build_p5_master_pool(c_p2, raw_4to5, fee_mode="030", use_pass_top1=False)
    all_codes = set(mp_030["code"].astype(str).str.zfill(6))
    zt_lu, f5_zt_hhmm = bw.load_zt_and_5m_lookups(all_codes)
    print(f"  Loaded zt_lu={len(zt_lu)} keys, f5_zt_hhmm={len(f5_zt_hhmm)} keys", flush=True)

    rd051_feat = pd.read_parquet(f"{bw.RD051}/rd051_self_pattern_features_pit.parquet")
    ev6 = pd.read_parquet(f"{bw.RD052}/rd052_exit_scorecard_events.parquet")

    rk = bw.base_v22_rank_fn()
    specs = [
        ("D0_Single_100", "D_BASE", [1.0], False, "none", False, False),
        ("D1_Dual_50_50", "D_FIXED_2S", [0.5, 0.5], False, "none", False, False),
        ("D2_Dual_60_40", "D_FIXED_2S", [0.6, 0.4], False, "none", False, False),
        ("D3_Dual_70_30", "D_FIXED_2S", [0.7, 0.3], False, "none", False, False),
        ("D4_Tri_33_33_33", "D_FIXED_3S", [1.0/3.0, 1.0/3.0, 1.0/3.0], False, "none", False, False),
        ("D5a_Cond_60_40_PassD0", "D5_COND_2S", [0.6, 0.4], True, "passed_d0", False, False),
        ("D5b_Cond_70_30_PassD0", "D5_COND_2S", [0.7, 0.3], True, "passed_d0", False, False),
        ("D5c_Cond_60_40_PassD0_ProfOrZT", "D5_COND_2S", [0.6, 0.4], True, "passed_d0_and_prof_or_zt", False, False),
        ("D5d_Cond_70_30_PassD0_ProfOrZT", "D5_COND_2S", [0.7, 0.3], True, "passed_d0_and_prof_or_zt", False, False),
        ("D5e_Cond_60_40_PassD0_Or_D0ZT5m", "D5_COND_2S", [0.6, 0.4], True, "passed_d0_or_d0_zt5m", False, False),
        ("D5f_Cond_70_30_PassD0_Or_D0ZT5m", "D5_COND_2S", [0.7, 0.3], True, "passed_d0_or_d0_zt5m", False, False),
        ("D5g_Cond_50_50_PassD0_Or_D0ZT5m", "D5_COND_2S", [0.5, 0.5], True, "passed_d0_or_d0_zt5m", False, False),
        # Bonus combos: Dual Slot + RD052 (3to4/pry/4to5 ZT) and + B4 (pry 150-164)
        ("D1_50_50_plus_RD052", "D_COMBO", [0.5, 0.5], False, "none", True, False),
        ("D2_60_40_plus_RD052", "D_COMBO", [0.6, 0.4], False, "none", True, False),
        ("D3_70_30_plus_RD052", "D_COMBO", [0.7, 0.3], False, "none", True, False),
        ("D1_50_50_plus_RD052_B4", "D_COMBO", [0.5, 0.5], False, "none", True, True),
        ("D2_60_40_plus_RD052_B4", "D_COMBO", [0.6, 0.4], False, "none", True, True),
    ]

    results_rebal = {"030": {}, "050": {}}
    results_cash = {"030": {}, "050": {}}
    csv_rows = []

    def _add_csv_row(sid: str, acct_mode: str, fee: str, ev: dict):
        mq = ev["monthly_quarterly"]
        da = ev.get("diff_audit", {})
        add_is = da.get("added_stats", {}).get("IS_2123", {})
        add_oos = da.get("added_stats", {}).get("OOS_2426", {})
        add_all = da.get("added_stats", {}).get("FULL_5Y", {})
        w5, wis, woos, wwf, w25, w26, wh2 = [
            ev["windows"][wn] for wn in ("FULL_5Y", "IS_2123", "OOS_2426", "WF_2326", "Y2025_2026", "Y2026", "Y2026_H2")
        ]
        csv_rows.append({
            "exp_id": sid, "group": ev["group"], "acct_mode": acct_mode, "fee": fee,
            "n": w5["n"], "tpy": w5["trades_per_year"], "wr": w5["wr_pct"], "plr": w5["plr"], "mean": w5["mean_pct"],
            "nav_5y": w5["nav"], "ex5_5y": w5["ex_top5_nav"], "top5_share": w5["top5_log_share_pct"],
            "mdd_5y": w5["daily_mdd_pct"], "dd2_5y": w5["second_mdd_pct"], "sh_5y": w5["daily_sharpe"], "cal_5y": w5["daily_calmar"],
            "ex_csi_5y": w5["excess_csi300_pp"], "exp_5y": w5["exposure_pct"],
            "nav_is": wis["nav"], "wr_is": wis["wr_pct"], "mdd_is": wis["daily_mdd_pct"], "sh_is": wis["daily_sharpe"],
            "nav_oos": woos["nav"], "wr_oos": woos["wr_pct"], "mdd_oos": woos["daily_mdd_pct"], "sh_oos": woos["daily_sharpe"],
            "nav_wf": wwf["nav"], "nav_2526": w25["nav"], "nav_2026": w26["nav"], "mdd_2026": w26["daily_mdd_pct"], "wr_2026": w26["wr_pct"], "nav_26h2": wh2["nav"],
            "m60_pos_cnt": mq["m60_2112_2611"]["pos_cnt"], "m60_pos_pct": mq["m60_2112_2611"]["pos_pct"],
            "m61_pos_cnt": mq["m61_all_cal"]["pos_cnt"], "m61_pos_pct": mq["m61_all_cal"]["pos_pct"],
            "m_act_pos_pct": mq["m_active_only"]["pos_pct"],
            "q20_pos_cnt": mq["q20_22q1_26q4"]["pos_cnt"], "q20_pos_pct": mq["q20_22q1_26q4"]["pos_pct"],
            "q21_pos_cnt": mq["q21_all_cal"]["pos_cnt"], "q21_pos_pct": mq["q21_all_cal"]["pos_pct"],
            "min_mo_pct": mq["m61_all_cal"]["min_pct"], "min_q_pct": mq["q21_all_cal"]["min_pct"],
            "n_added": da.get("n_added", 0), "n_removed": da.get("n_removed", 0),
            "add_wr_all": add_all.get("wr_pct"), "add_mean_all": add_all.get("mean_pct"),
            "add_n_is": add_is.get("n"), "add_wr_is": add_is.get("wr_pct"), "add_mean_is": add_is.get("mean_pct"),
            "add_n_oos": add_oos.get("n"), "add_wr_oos": add_oos.get("wr_pct"), "add_mean_oos": add_oos.get("mean_pct"),
            "p_5y": ev["paired_vs_base"].get("FULL_5Y", {}).get("paired_perm_p_2sided"),
            "p_oos": ev["paired_vs_base"].get("OOS_2426", {}).get("paired_perm_p_2sided"),
        })

    for fm in ("030", "050"):
        print(f"\n[Dir 2 | fee={fm}bps] Running Fixed-Weight Rebalanced & Cash-Account Multi-Slot ...", flush=True)
        mp_f = p5.build_p5_master_pool(c_p2, raw_4to5, fee_mode=fm, use_pass_top1=False)
        rd52_map = bw.build_rd052_zt_maps(ev6, strats_only={"3to4", "pry", "4to5"})[fm]
        mp_f_r52, _ = bw.apply_rd052_to_master_df(mp_f, rd52_map, idx_5y)
        pools_sub = bw.extract_suboptimal_pools(c_p2, c_base, rd051_feat, fee_mode=fm)
        edf_b4 = pools_sub["pry_p2_150_164"].copy()
        edf_b4, _ = bw.apply_rd052_to_master_df(edf_b4, rd52_map, idx_5y)

        # Build combo master df with rank 950 for B4
        mp_f_r52_b4 = mp_f_r52.copy()
        mp_f_r52_b4["_is_p6"] = False
        edf_b4["_is_p6"] = True
        comb_r52_b4 = pd.concat([mp_f_r52_b4, edf_b4], ignore_index=True)

        def _rk_b4(df_in: pd.DataFrame) -> np.ndarray:
            rk_b = rk(df_in)
            if "_is_p6" in df_in.columns:
                return np.where(df_in["_is_p6"].to_numpy(bool), 950, rk_b)
            return rk_b

        ref_rebal = None
        ref_cash = None

        for sid, grp, ws, core_o, s0g, use_r52, use_b4 in specs:
            if use_r52 and use_b4:
                m_use, rk_use = comb_r52_b4, _rk_b4
            elif use_r52:
                m_use, rk_use = mp_f_r52, rk
            else:
                m_use, rk_use = mp_f, rk

            sim_rb = bw.run_multislot_fixed_rebal(
                m_use, rk_use, cal_5y, ws, allow_untrig=True,
                slot1_core_only=core_o, slot0_gate=s0g, zt_lu=zt_lu, f5_zt_hhmm=f5_zt_hhmm,
            )
            if ref_rebal is None:
                ref_rebal = sim_rb
            ev_rb = bw.evaluate_full_suite(sid, grp, sim_rb, c_p2, base_sim_ref=ref_rebal, weights=ws)
            results_rebal[fm][sid] = ev_rb
            _add_csv_row(sid, "Rebal", fm, ev_rb)

            # Also run Strict Cash Account on core D0..D5 schemes (skip redundant combos at 050 if needed, actually it's super fast!)
            sim_ca = bw.run_multislot_cash_account(
                m_use, rk_use, cal_5y, ws, allow_untrig=True,
                slot1_core_only=core_o, slot0_gate=s0g, zt_lu=zt_lu, f5_zt_hhmm=f5_zt_hhmm,
            )
            if ref_cash is None:
                ref_cash = sim_ca
            ev_ca = bw.evaluate_full_suite(sid, grp, sim_ca, c_p2, base_sim_ref=ref_cash, weights=ws, cash_mode=True)
            results_cash[fm][sid] = ev_ca
            _add_csv_row(sid, "CashAcct", fm, ev_ca)

    trunc_d2 = run_truncation_proof_dir2(zt_lu, f5_zt_hhmm)

    out_d2 = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 2),
        "rebalanced_fixed_weight": results_rebal,
        "cash_account_non_rebal": results_cash,
        "truncation_proof_20241231": trunc_d2,
    }
    with open(f"{OUT_DIR}/dir2_multislot.json", "w", encoding="utf-8") as f:
        json.dump(bw.sanitize_json(out_d2), f, ensure_ascii=False, indent=2)
    df_csv = pd.DataFrame(csv_rows)
    df_csv.to_csv(f"{OUT_DIR}/dir2_multislot.csv", index=False, encoding="utf-8-sig")

    # Assemble master summary JSON combining Dir 1 and Dir 2
    dir1_path = f"{OUT_DIR}/dir1_empty_fill_rd052.json"
    dir1_data = json.load(open(dir1_path, encoding="utf-8")) if os.path.exists(dir1_path) else {}
    master = {
        "task": "V22.0 Broad-Win Expansion & Robustness Audit (Dir 1 Empty-Fill + RD052 & Dir 2 Multi-Slot)",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "baseline_ssot": "Pure_V21_P2_SJ114_E4_Pos5",
        "direction1_empty_fill_and_rd052": dir1_data,
        "direction2_multislot": out_d2,
    }
    with open(f"{OUT_DIR}/broad_win_expansion_summary.json", "w", encoding="utf-8") as f:
        json.dump(bw.sanitize_json(master), f, ensure_ascii=False, indent=2)

    print(f"\n[DONE Dir 2 in {time.time()-t0:.1f}s] Saved broad_win_expansion_summary.json & dir2_multislot.csv")
    print("\n=== DIR 2 REBAL @ 030bps SUMMARY ===")
    sub_rb = df_csv[(df_csv["acct_mode"] == "Rebal") & (df_csv["fee"] == "030")][[
        "exp_id", "n", "tpy", "wr", "plr", "mean", "nav_5y", "ex5_5y", "mdd_5y", "sh_5y", "cal_5y",
        "nav_is", "nav_oos", "nav_2026", "mdd_2026", "m60_pos_cnt", "q20_pos_cnt", "add_wr_is", "add_wr_oos"
    ]]
    print(sub_rb.to_string(index=False))

    print("\n=== DIR 2 CASH_ACCOUNT @ 030bps SUMMARY ===")
    sub_ca = df_csv[(df_csv["acct_mode"] == "CashAcct") & (df_csv["fee"] == "030")][[
        "exp_id", "n", "wr", "nav_5y", "mdd_5y", "sh_5y", "cal_5y", "nav_is", "nav_oos", "nav_2026", "mdd_2026", "m60_pos_cnt", "q20_pos_cnt"
    ]]
    print(sub_ca.to_string(index=False))


if __name__ == "__main__":
    main()
