#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""task3_4in1_unshackle_check.py — Task 3: Did tuned_dof<=15 hurt rd_4in1_atomic_rebuild_20261203, or was failure fundamental?
Read-only audit of summary.json + step1_ablation_103rules.csv + empirical test of lifting 4-in-1 from 14 DOF to 28 prior-signed atoms.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
D4_DIR = SIM / "backtests_astock/rd_4in1_atomic_rebuild_20261203"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"

sys.path.insert(0, str(D4_DIR))
import atomic_core_lib as ac  # noqa: E402
import eval_lib as ev  # noqa: E402


def pwl(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    span = max(hi - lo, 1e-9)
    return np.clip((np.asarray(x, dtype=np.float64) - lo) / span, 0.0, 1.0)


def compute_28_atom_4in1(df: pd.DataFrame) -> pd.DataFrame:
    """Lift 4-in-1 from 14 DOF to 28 prior-signed physical atoms (equal-weight extension on top of smooth gate)."""
    base_sc = ac.score_unified_4in1(df)
    s_vec = df["prev_streak"].to_numpy(dtype=np.int32)

    # 14 additional prior-signed physical atoms available in univ_trunc2024 & univ_full (zero fitting):
    a1 = 1.0 - pwl(df["pre_d0_pct"].fillna(0.0).to_numpy(float), 0.02, 0.09)         # flat/calm launch day D0
    a2 = pwl(df["plate_open_lead"].fillna(0.0).to_numpy(float), 0.0, 0.03)            # plate open lead over peers
    a3 = 1.0 - pwl(df["board_open_rk_pct"].fillna(0.5).to_numpy(float), 0.1, 0.8)     # top open rank within same streak
    a4 = 1.0 - pwl(df["board_rival_cnt"].fillna(5.0).to_numpy(float), 2.0, 10.0)      # less same-streak overcrowding
    a5 = pwl(df["sw2_zt_1d_t1"].fillna(0.0).to_numpy(float), 1.0, 4.0)                # SW2 sector ZT echo
    a6 = pwl(df["sw2_rel_str2d_t1"].fillna(0.0).to_numpy(float), 0.0, 0.04)           # SW2 2d relative strength
    a7 = 1.0 - pwl(df["mkt10_nuke_cnt_t1"].fillna(1.0).to_numpy(float), 1.0, 6.0)     # anti-nuke guardrail
    a8 = 1.0 - pwl(df["mkt10_dt_cnt_t1"].fillna(5.0).to_numpy(float), 5.0, 25.0)      # anti-limit-down market freeze
    a9 = pwl(df["csi300_ret_5d_t1"].fillna(0.0).to_numpy(float), -0.03, 0.03)         # macro beta not collapsing
    a10 = 1.0 - pwl(df["vol_ratio_20d"].fillna(1.5).to_numpy(float), 1.5, 4.0)        # moderate volume expansion
    a11 = pwl(df["prev_open_board_cnt"].fillna(0.0).to_numpy(float), 0.0, 2.0)        # D-1 healthy turnover reopen (except yizi)
    a12 = 1.0 - pwl(df["prev_dip_pct"].fillna(0.0).to_numpy(float), -0.02, 0.06)      # intraday shakeout dip on D-1
    a13 = df["notice_ma"].fillna(False).to_numpy(float)                               # M&A/contract catalyst
    a14 = 1.0 - pwl(df["xq_cnt_pre"].fillna(0.0).to_numpy(float), 1.0, 6.0)           # anti-retail Xueqiu overheat

    extra_sum = a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11 + a12 + a13 + a14  # in [0, 14]
    extra_norm = extra_sum / 14.0 * 4.0  # put on [0, 4] equal footing with original 4 pillars ([0, 4])

    # Equal 50/50 blend of original 14 physical clues + 14 extra physical clues -> total 28 prior-signed atoms
    score_28 = base_sc["smooth_gate"].to_numpy(float) * (0.5 * (base_sc["p_launch"] + base_sc["p_chip"] + base_sc["p_echelon"] + base_sc["p_guardrail"]).to_numpy(float) + 0.5 * extra_norm)

    out = base_sc.copy()
    out["score_28"] = score_28
    out["extra_norm"] = extra_norm
    return out


def main() -> None:
    t0 = time.time()
    sj = json.loads((D4_DIR / "summary.json").read_text(encoding="utf-8"))
    rules = pd.read_csv(D4_DIR / "step1_ablation_103rules.csv")

    # 1. Forensic summary of 103 rules
    by_strat = {}
    for st, grp in rules.groupby("strategy"):
        n_tot = len(grp)
        n_both = int(((grp["is21_23_ew_sp"] > 0) & (grp["val24_ex924_ew_sp"] > 0)).sum())
        n_cw = int(((grp["cold_ew_sp"] > 0) & (grp["warm_ew_sp"] > 0)).sum())
        n_neg_val = int((grp["val24_ex924_ew_sp"] < 0).sum())
        n_neg_is = int((grp["is21_23_ew_sp"] < 0).sum())
        n_collinear = int((grp["atom_role"] == "COLLINEAR_REDUNDANT").sum())
        n_tier_spec = int(grp["atom_role"].isin(["TIER_SPECIFIC", "LOAD_BEARING_WALL"]).sum())
        by_strat[st] = {
            "n_rules": n_tot,
            "both_is_val_pos": n_both,
            "cold_warm_pos": n_cw,
            "neg_is": n_neg_is,
            "neg_val_ex924": n_neg_val,
            "collinear_redundant": n_collinear,
            "tier_specific_or_lbw": n_tier_spec,
        }

    # 2. Load univ_trunc2024.parquet & univ_full.parquet (read-only) to test 28-atom unshackled 4in1
    df_tr = pd.read_parquet(D4_DIR / "_cache/univ_trunc2024.parquet")
    df_tr = df_tr[(df_tr["buy_date"] >= "2021-11-16") & df_tr["dly_ret_030"].notna()].copy().reset_index(drop=True)
    df_fl = pd.read_parquet(D4_DIR / "_cache/univ_full.parquet")
    df_fl = df_fl[(df_fl["buy_date"] >= "2021-11-16") & df_fl["dly_ret_030"].notna()].copy().reset_index(drop=True)

    sc_tr = compute_28_atom_4in1(df_tr)
    sc_fl = compute_28_atom_4in1(df_fl)
    base_tr = df_tr[df_tr["hygiene_ok"]].copy()
    base_fl = df_fl[df_fl["hygiene_ok"]].copy()

    # Freeze threshold strictly on DEV (df_tr) so n_slot ~ 80-90 in DEV (comparable to 14-DOF's 82 DEV slots)
    dev_scan = []
    for thr in (2.30, 2.40, 2.50, 2.60, 2.70):
        el_d = df_tr[df_tr["hygiene_ok"] & (sc_tr["smooth_gate"] >= 0.55) & (sc_tr["score_28"] >= thr)].copy()
        el_d["sort_score"] = sc_tr.loc[el_d.index, "score_28"]
        el_d["tiebreak"] = sc_tr.loc[el_d.index, "tiebreak"]
        sl_d = ev.sim_single_slot(el_d)
        mi = ev.calc_slice_metrics(el_d, sl_d, base_tr, "dly_ret_030", "dly_ret_080", "2021-11-16", "2023-12-31", False)
        mv = ev.calc_slice_metrics(el_d, sl_d, base_tr, "dly_ret_030", "dly_ret_080", "2024-01-01", "2024-12-31", True)
        dev_scan.append({"thr": thr, "n_dev_slot": len(sl_d), "is_ew": mi["ew_pct"], "is_slot": mi["slot_mean_pct"], "val_ew": mv["ew_pct"], "val_slot": mv["slot_mean_pct"], "val_ex3": mv["slot_ex3_pct"]})
        print(f"  [28-Atom DEV thr={thr:.2f}] n_dev={len(sl_d):3d} | IS ew={mi['ew_pct']:+5.2f}% sl={mi['slot_mean_pct']:+5.2f}% | VAL ew={mv['ew_pct']:+5.2f}% sl={mv['slot_mean_pct']:+5.2f}%(ex3={mv['slot_ex3_pct']:+5.2f}%)", flush=True)

    # Evaluate thr=2.50 (best/matched selectivity on DEV) on VAULT_25_26 and FULL_21_26
    thr_pick = 2.50
    vault_res = {}
    for nm, thr_use in [("Unshackled_4in1_28F_ge250", 2.50), ("Unshackled_4in1_28F_ge260", 2.60)]:
        el_f = df_fl[df_fl["hygiene_ok"] & (sc_fl["smooth_gate"] >= 0.55) & (sc_fl["score_28"] >= thr_use)].copy()
        el_f["sort_score"] = sc_fl.loc[el_f.index, "score_28"]
        el_f["tiebreak"] = sc_fl.loc[el_f.index, "tiebreak"]
        sl_f = ev.sim_single_slot(el_f)
        m_is = ev.calc_slice_metrics(el_f, sl_f, base_fl, "dly_ret_030", "dly_ret_080", "2021-11-16", "2023-12-31", False)
        m_val = ev.calc_slice_metrics(el_f, sl_f, base_fl, "dly_ret_030", "dly_ret_080", "2024-01-01", "2024-12-31", True)
        m_vlt = ev.calc_slice_metrics(el_f, sl_f, base_fl, "dly_ret_030", "dly_ret_080", "2025-01-01", "2026-12-02", False)
        m_tf = ev.calc_slice_metrics(el_f, sl_f, base_fl, "dly_ret_030", "dly_ret_080", "2026-09-01", "2026-11-16", False)
        m_ful = ev.calc_slice_metrics(el_f, sl_f, base_fl, "dly_ret_030", "dly_ret_080", "2021-11-16", "2026-12-02", False)
        vault_res[nm] = {"IS": m_is, "VAL_EX924": m_val, "VAULT_25_26": m_vlt, "TRUE_FUTURE_2609": m_tf, "FULL": m_ful}
        print(
            f"  [{nm}] VAULT: n={m_vlt['n_slot']} wr={m_vlt['slot_wr_pct']}% slot={m_vlt['slot_mean_pct']:+.2f}%(ex3={m_vlt['slot_ex3_pct']:+.2f}%,nav={m_vlt['slot_mult']:.2f}x,mdd={m_vlt['slot_mdd_pct']}%) "
            f"ew={m_vlt['ew_pct']:+.2f}%(sel={m_vlt['sel_alpha_ew_pp']:+.2f}pp) 80b={m_vlt['slot_80bps_pct']:+.2f}% | "
            f"TF2609: n={m_tf['n_slot']} slot={m_tf['slot_mean_pct']:+.2f}%",
            flush=True,
        )

    out = {
        "orig_14dof_summary": {
            "verdict": sj["verdict"],
            "d15": sj["d15_metrics"],
            "blind_draw_20k": sj["blind_draw_20k"],
            "h2h_v25_vault": sj["head2head_vs_v25_4ladder"]["V25_Orig_4Ladder"]["VAULT_25_26"],
            "h2h_atomic_vault": sj["head2head_vs_v25_4ladder"]["Atomic_4in1_14DOF"]["VAULT_25_26"],
            "h2h_v25_tf": sj["head2head_vs_v25_4ladder"]["V25_Orig_4Ladder"]["TRUE_FUTURE_2609"],
            "h2h_atomic_tf": sj["head2head_vs_v25_4ladder"]["Atomic_4in1_14DOF"]["TRUE_FUTURE_2609"],
        },
        "rules_103_audit_by_strategy": by_strat,
        "dev_scan_28atom": dev_scan,
        "vault_28atom": vault_res,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (CACHE_DIR / "task3_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Task 3 DONE in {time.time() - t0:.1f}s] Saved task3_results.json", flush=True)


if __name__ == "__main__":
    main()
