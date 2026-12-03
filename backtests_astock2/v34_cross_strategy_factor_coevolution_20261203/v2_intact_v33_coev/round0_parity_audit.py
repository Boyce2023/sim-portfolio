#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
round0_parity_audit.py — Round 0 Exact Parity Verification & Intact V3.3 Baselines.
Verifies:
  1) Engine parity (simulate_v2_single_slot & simulate_v2_merged reproduce S1=4.372x, S2=13.651x,
     S3=5.833x, S3_Theme=7.8949x, S4=7.0575x, Merged=34.5512x at 0.0000 diff).
  2) Rebuilt raw-parquet V2 intact baselines through 2026-11-27 and 2026-12-02:
     - S1 (4.3720x exact)
     - S2 live per-stock fh (1.48x) vs S2 Q1/Q3 core-Top10 fh_qcore (12.89x, matching S2_ORIG 13.65x)
     - S3 intact & S3_Theme_SecIn20
     - S4 intact (fixed k2_sh_5d = sh_5)
     - 4-Way Merged (S1 + S2_qcore + S3 + S4)
Saves _cache/v2_ref_baselines.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

V2_DIR = Path(__file__).resolve().parent
if str(V2_DIR) not in sys.path:
    sys.path.insert(0, str(V2_DIR))

import v2_intact_bridge as v2  # noqa: E402
import v3_coev_factor_bridge as br  # noqa: E402

STEP5_JSON = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v33_s1_s3_local_pit_theme_20261202/step5_results.json")
S2_CSV = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v32_s2_sector_first_leader_20261202/_trades_sa_S2_ORIG.csv")
S2_COMPACT = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v32_s2_sector_first_leader_20261202/_cand_full_compact.parquet")
S3_COMPACT = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v33_s1_s3_local_pit_theme_20261202/s3_theme_candidates_full.parquet")
S4_COMPACT = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v33_s1_s3_local_pit_theme_20261202/s4_theme_candidates_full.parquet")


def _compare_trades(name: str, tr_new: pd.DataFrame, tr_ref: pd.DataFrame) -> dict:
    n_new, n_ref = int(len(tr_new)), int(len(tr_ref))
    prod_new = round(float(np.prod(1.0 + tr_new["ret"].to_numpy(float))) if n_new else 1.0, 6)
    prod_ref = round(float(np.prod(1.0 + tr_ref["ret"].to_numpy(float))) if n_ref else 1.0, 6)
    same_len = (n_new == n_ref)
    max_ret_diff = 0.0
    mismatches = []
    if same_len and n_new > 0:
        for idx in range(n_new):
            rn, rr = tr_new.iloc[idx], tr_ref.iloc[idx]
            ed_ok = str(rn["entry_date"]) == str(rr["entry_date"])
            tk_ok = str(rn["ticker"]) == str(rr["ticker"])
            rd = abs(float(rn["ret"]) - float(rr["ret"]))
            max_ret_diff = max(max_ret_diff, rd)
            if (not ed_ok) or (not tk_ok) or rd > 1e-4:
                mismatches.append({
                    "idx": idx,
                    "new": (str(rn["entry_date"]), str(rn["ticker"]), round(float(rn["ret"]), 5), float(rn["score"])),
                    "ref": (str(rr["entry_date"]), str(rr["ticker"]), round(float(rr["ret"]), 5), float(rr.get("score", 0))),
                })
    return {
        "name": name,
        "n_new": n_new,
        "n_ref": n_ref,
        "prod_new": prod_new,
        "prod_ref": prod_ref,
        "prod_diff": round(abs(prod_new - prod_ref), 6),
        "max_ret_diff": round(max_ret_diff, 6),
        "exact_trade_match": bool(same_len and len(mismatches) == 0),
        "mismatches_sample": mismatches[:5],
    }


def main() -> None:
    pools, sh = v2.build_and_cache_v2_assets(end_cutoff="2026-12-02", use_cache=True)
    for k, df in pools.items():
        v2.assert_v2_compliant(df, f"round0_{k}")

    step5 = json.loads(STEP5_JSON.read_text(encoding="utf-8"))
    end_p = "2026-11-27"

    # 1. Exact Engine Parity on Ref Scores + V2 S1
    t_s1_p, _ = v2.simulate_v2_single_slot(pools["S1"], sh, "score_v33_orig", 125.0, 40, 30.0, "B", "s1_tie_orig", True, 8, False, v2.IS_START, end_p, end_p)
    s2_ref = pd.read_parquet(S2_COMPACT); s2_ref["code"] = s2_ref["ticker"].str[:6]
    s2_rm = pd.merge(pools["S2"], s2_ref[["date", "code", "sc_orig", "tie_orig"]], on=["date", "code"], how="inner")
    t_s2_rm, _ = v2.simulate_v2_single_slot(s2_rm, sh, "sc_orig", 91.0, 10, 30.0, "B", "tie_orig", True, 0, False, v2.IS_START, end_p, end_p, prefilter_buyable_before_top3=True)

    s3_ref = pd.read_parquet(S3_COMPACT); s3_ref["code"] = s3_ref["ticker"].str[:6]
    s3_rm = pd.merge(pools["S3"], s3_ref[["date", "code", "score", "sc_T3_sec_in20"]], on=["date", "code"], how="inner")
    t_s3_rm, _ = v2.simulate_v2_single_slot(s3_rm, sh, "score", 118.0, 10, 30.0, "B", "s3_tie_orig", True, 0, False, v2.IS_START, end_p, end_p)
    t_s3th_rm, _ = v2.simulate_v2_single_slot(s3_rm, sh, "sc_T3_sec_in20", 118.0, 10, 30.0, "B", "s3_tie_orig", True, 0, False, v2.IS_START, end_p, end_p)

    s4_ref = pd.read_parquet(S4_COMPACT); s4_ref = s4_ref[s4_ref["orig_pass_gate"]].copy(); s4_ref["code"] = s4_ref["ticker"].str[:6]
    s4_rm = pd.merge(pools["S4"], s4_ref[["date", "code", "orig_sc"]], on=["date", "code"], how="inner")
    t_s4_rm, _ = v2.simulate_v2_single_slot(s4_rm, sh, "orig_sc", 118.0, 20, 30.0, "B", "j", False, 0, False, v2.IS_START, end_p, end_p)

    cfgs_ref = {
        "S1": {"df": pools["S1"], "score_col": "score_v33_orig", "thr": 125.0, "H": 40, "tie_col": "s1_tie_orig"},
        "S2": {"df": s2_rm, "score_col": "sc_orig", "thr": 91.0, "H": 10, "tie_col": "tie_orig"},
        "S3": {"df": s3_rm, "score_col": "score", "thr": 118.0, "H": 10, "tie_col": "s3_tie_orig"},
        "S4": {"df": s4_rm, "score_col": "orig_sc", "thr": 118.0, "H": 20, "tie_col": "j"},
    }
    t_m_rm, _ = v2.simulate_v2_merged(cfgs_ref, sh, 30.0, "B", v2.IS_START, end_p, end_p, False, False)

    cfgs_ref3th = dict(cfgs_ref)
    cfgs_ref3th["S3"] = {"df": s3_rm, "score_col": "sc_T3_sec_in20", "thr": 118.0, "H": 10, "tie_col": "s3_tie_orig"}
    t_m3th_rm, _ = v2.simulate_v2_merged(cfgs_ref3th, sh, 30.0, "B", v2.IS_START, end_p, end_p, False, False)

    engine_parity = [
        _compare_trades("S1_Base_C125_V2", t_s1_p, pd.DataFrame(step5["standalone"]["S1_Base_C125"]["Mode_B"]["trades"])),
        _compare_trades("S2_ORIG_Engine", t_s2_rm, pd.read_csv(S2_CSV)),
        _compare_trades("S3_Base_118_Engine", t_s3_rm, pd.DataFrame(step5["standalone"]["S3_Base_118"]["Mode_B"]["trades"])),
        _compare_trades("S3_Theme_SecIn20_Engine", t_s3th_rm, pd.DataFrame(step5["standalone"]["S3_Theme_SecIn20"]["Mode_B"]["trades"])),
        _compare_trades("S4_Base_118_Engine", t_s4_rm, pd.DataFrame(step5["standalone"]["S4_Base_118"]["Mode_B"]["trades"])),
        _compare_trades("Merged_V33_Base_Engine", t_m_rm, pd.DataFrame(step5["merged"]["V33_Base_SW2"]["Mode_B"]["trades"])),
        _compare_trades("Merged_V33_PlusS3Th_Engine", t_m3th_rm, pd.DataFrame(step5["merged"]["V33_Plus_S3_Theme"]["Mode_B"]["trades"])),
    ]
    print("=== ROUND 0 ENGINE PARITY (2021-01-04..2026-11-27) ===")
    for p in engine_parity:
        print(f"  {p['name']:28s} | n={p['n_new']}/{p['n_ref']} | prod={p['prod_new']:.4f}/{p['prod_ref']:.4f} (diff={p['prod_diff']:.6f}) | exact={p['exact_trade_match']}")

    # 2. Full 2021-01-04..2026-12-02 Rebuilt Raw-Parquet Intact V3.3 Baselines
    s4_strict = (pools["S4"]["s4_strict_gate"] == 1).to_numpy(bool)
    b_s1 = v2.eval_v2_d15_suite(pools["S1"], sh, "score_v33_orig", 125.0, 40, tie_col="s1_tie_orig", s1_cooldown=8, s1_upgrade=False, open_vault=True)
    b_s2_per = v2.eval_v2_d15_suite(pools["S2"], sh, "score_v33_orig", 91.0, 10, tie_col="s2_tie_orig", open_vault=True, prefilter_buyable_before_top3=True)
    b_s2_qc = v2.eval_v2_d15_suite(pools["S2"], sh, "score_v33_qcore", 91.0, 10, tie_col="s2_tie_orig", open_vault=True, prefilter_buyable_before_top3=True)
    b_s3 = v2.eval_v2_d15_suite(pools["S3"], sh, "score_v33_orig", 118.0, 10, tie_col="s3_tie_orig", open_vault=True)
    b_s3th = v2.eval_v2_d15_suite(pools["S3"], sh, "score_theme_secin20", 118.0, 10, tie_col="s3_tie_orig", open_vault=True)
    b_s4 = v2.eval_v2_d15_suite(pools["S4"], sh, "score_v33_orig", 118.0, 20, tie_col="j", open_vault=True, extra_filter=s4_strict)

    # Also evaluate exact ref-score suites over 2021-01-04..2026-11-27 for reference splits (IS/VAL_EX924/VAULT/FULL)
    def _eval_ref_splits(tr_df: pd.DataFrame, max_end: str = end_p) -> dict:
        c3 = sh["csi300_cc_ret"]
        ds = sh["dates"]
        out = {}
        for nm, lo, hi, ex924 in [
            ("IS", v2.IS_START, v2.IS_END, False),
            ("VAL_EX924", v2.VAL_START, v2.VAL_END, True),
            ("VAULT", v2.VAULT_START, max_end, False),
            ("FULL_30BPS", v2.IS_START, max_end, False),
        ]:
            m = (tr_df["entry_date"] >= lo) & (tr_df["entry_date"] <= hi)
            if nm in ("IS", "VAL_EX924"):
                m &= (tr_df["exit_date"] <= hi)
            if ex924:
                m &= ~((tr_df["signal_date"] >= v2.VAL_924_LO) & (tr_df["signal_date"] <= v2.VAL_924_HI))
            sub = tr_df[m]
            i0 = int(np.searchsorted(ds, lo, side="left"))
            i1 = int(np.searchsorted(ds, hi, side="right")) - 1
            rets = sub["ret"].to_numpy(float) if len(sub) else np.array([], float)
            rs_s = np.sort(rets) if len(rets) > 3 else rets
            out[nm] = {
                "n_trades": int(len(sub)),
                "win_rate_pct": round(float(np.mean(rets > 0) * 100.0), 2) if len(rets) else 0.0,
                "mean_ret_pct": round(float(np.mean(rets) * 100.0), 2) if len(rets) else 0.0,
                "med_ret_pct": round(float(np.median(rets) * 100.0), 2) if len(rets) else 0.0,
                "mult": round(float(np.prod(1.0 + rets)) if len(rets) else 1.0, 3),
                "ex3_mult": round(float(np.prod(1.0 + rs_s[:-3])) if len(rets) > 3 else 1.0, 3),
                "avg_hold_days": round(float(sub["hold_days"].mean()), 1) if len(sub) else 0.0,
            }
        return out

    def _eval_merged_splits(cfgs: dict, end_d: str) -> dict:
        out = {}
        out["IS"] = v2.simulate_v2_merged(cfgs, sh, 30.0, "B", v2.IS_START, v2.IS_END, v2.IS_END, False, False)[1]
        out["VAL_RAW"] = v2.simulate_v2_merged(cfgs, sh, 30.0, "B", v2.VAL_START, v2.VAL_END, v2.VAL_END, False, False)[1]
        out["VAL_EX924"] = v2.simulate_v2_merged(cfgs, sh, 30.0, "B", v2.VAL_START, v2.VAL_END, v2.VAL_END, True, False)[1]
        out["VAULT"] = v2.simulate_v2_merged(cfgs, sh, 30.0, "B", v2.VAULT_START, end_d, end_d, False, False)[1]
        out["FULL_30BPS"] = v2.simulate_v2_merged(cfgs, sh, 30.0, "B", v2.IS_START, end_d, end_d, False, False)[1]
        out["FULL_120BPS"] = v2.simulate_v2_merged(cfgs, sh, 120.0, "B", v2.IS_START, end_d, end_d, False, False)[1]
        out["FULL_MODE_A"] = v2.simulate_v2_merged(cfgs, sh, 30.0, "A", v2.IS_START, end_d, end_d, False, False)[1]
        return out

    cfgs_v2_qc = {
        "S1": {"df": pools["S1"], "score_col": "score_v33_orig", "thr": 125.0, "H": 40, "tie_col": "s1_tie_orig"},
        "S2": {"df": pools["S2"], "score_col": "score_v33_qcore", "thr": 91.0, "H": 10, "tie_col": "s2_tie_orig"},
        "S3": {"df": pools["S3"], "score_col": "score_v33_orig", "thr": 118.0, "H": 10, "tie_col": "s3_tie_orig"},
        "S4": {"df": pools["S4"], "score_col": "score_v33_orig", "thr": 118.0, "H": 20, "tie_col": "j", "extra_filter": s4_strict},
    }
    cfgs_v2_qc_3th = dict(cfgs_v2_qc)
    cfgs_v2_qc_3th["S3"] = {"df": pools["S3"], "score_col": "score_theme_secin20", "thr": 118.0, "H": 10, "tie_col": "s3_tie_orig"}

    end_full = str(sh["dates"][-1])
    def _strip(d: dict) -> dict:
        return {k: v for k, v in d.items() if k != "trades_full"}

    ref_full = {
        "cutoff_parity": end_p,
        "cutoff_full": end_full,
        "engine_parity": engine_parity,
        "prod_ref_splits_20261127": {
            "S1_Base_C125": _eval_ref_splits(pd.DataFrame(step5["standalone"]["S1_Base_C125"]["Mode_B"]["trades"])),
            "S2_ORIG": _eval_ref_splits(pd.read_csv(S2_CSV)),
            "S3_Base_118": _eval_ref_splits(pd.DataFrame(step5["standalone"]["S3_Base_118"]["Mode_B"]["trades"])),
            "S3_Theme_SecIn20": _eval_ref_splits(pd.DataFrame(step5["standalone"]["S3_Theme_SecIn20"]["Mode_B"]["trades"])),
            "S4_Base_118": _eval_ref_splits(pd.DataFrame(step5["standalone"]["S4_Base_118"]["Mode_B"]["trades"])),
            "Merged_V33_Base_SW2": _eval_ref_splits(pd.DataFrame(step5["merged"]["V33_Base_SW2"]["Mode_B"]["trades"])),
            "Merged_V33_Plus_S3_Theme": _eval_ref_splits(pd.DataFrame(step5["merged"]["V33_Plus_S3_Theme"]["Mode_B"]["trades"])),
        },
        "v2_rebuilt_20261202": {
            "S1": _strip(b_s1),
            "S2_perstock": _strip(b_s2_per),
            "S2_qcore": _strip(b_s2_qc),
            "S3": _strip(b_s3),
            "S3_Theme_SecIn20": _strip(b_s3th),
            "S4": _strip(b_s4),
            "Merged_V2_Qcore_SW2": _eval_merged_splits(cfgs_v2_qc, end_full),
            "Merged_V2_Qcore_S3Theme": _eval_merged_splits(cfgs_v2_qc_3th, end_full),
            "Merged_Ref_20261127": _eval_merged_splits(cfgs_ref, end_p),
        },
    }
    out_p = V2_DIR / "_cache/v2_ref_baselines.json"
    out_p.write_text(json.dumps(ref_full, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== INTACT V3.3 REBUILT FULL BASELINES (2021-01-04..2026-12-02, Mode B 30bps) ===")
    for nm, b in ref_full["v2_rebuilt_20261202"].items():
        f30 = b["FULL_30BPS"]
        print(f"  {nm:26s} | n={f30['n_trades']:2d} wr={f30['win_rate_pct']:5.1f}% | IS={b['IS']['mult']:6.3f}x VAL_EX={b['VAL_EX924']['mult']:6.3f}x VAULT={b['VAULT']['mult']:6.3f}x | FULL={f30['mult']:6.3f}x MDD={f30['mdd_pct']:6.2f}% Ex3={f30['ex3_mult']:6.3f}x 120b={b['FULL_120BPS']['mult']:6.3f}x CSIex={f30['excess_csi300_pct']:+7.1f}%")
    print("\n=== PROD DEC-2 REF SPLITS (2021-01-04..2026-11-27) ===")
    for nm, b in ref_full["prod_ref_splits_20261127"].items():
        f30 = b["FULL_30BPS"]
        print(f"  {nm:26s} | n={f30['n_trades']:2d} wr={f30['win_rate_pct']:5.1f}% | IS={b['IS']['mult']:6.3f}x VAL_EX={b['VAL_EX924']['mult']:6.3f}x VAULT={b['VAULT']['mult']:6.3f}x | FULL={f30['mult']:6.3f}x Ex3={f30['ex3_mult']:6.3f}x")
    print("Saved:", out_p, "RSS MB:", br.rss_mb())


if __name__ == "__main__":
    main()
