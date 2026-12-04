#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_full_audit_and_vault.py — Single-shot VAULT (2025-2026) unlock + full V3.0 robustness audit."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _lib_5m_loader as l5  # noqa: E402
import _lib_20cm_audit as aud  # noqa: E402
import _lib_20cm_robustness as rob  # noqa: E402


def _fmt_epoch(d: dict[str, Any] | None) -> str:
    if not d or not d.get("n"):
        return "n=0"
    sel = d.get("sel_alpha_simp_pp")
    if sel is None:
        sel = d.get("sel_alpha_o2_pp", d.get("sel_alpha_ew_pp")) or 0
    return f"n={d['n']:3d},wr={d['wr_pct'] or 0:4.1f}%,m={d['mean_pct'] or 0:+5.2f}%(ex3={d['ex3_mean_pct'] or 0:+5.2f}),nav={d['nav']:.2f}x,mdd={d['mdd_pct']:.1f}%,sel={sel:+5.2f}pp"


def main() -> None:
    t0 = time.time()
    u_full = pickle.load(open(CACHE_DIR / "universe_full.pkl", "rb"))
    u_tr = pickle.load(open(CACHE_DIR / "universe_trunc2024.pkl", "rb"))

    el_f = u_full["elig"]
    cl_f = el_f[el_f["non_yizi_prev"]].copy().reset_index(drop=True)
    p_f = aud.compute_arch_pools(cl_f)
    cal_f, c300_f = u_full["cal_dates"], u_full["csi300_ret"]
    dc_f = u_full["daily_by_code"]

    el_t = u_tr["elig"]
    cl_t = el_t[el_t["non_yizi_prev"]].copy().reset_index(drop=True)
    p_t = aud.compute_arch_pools(cl_t)
    cal_t, c300_t = u_tr["cal_dates"], u_tr["csi300_ret"]
    dc_t = u_tr["daily_by_code"]

    raw12_f = cl_f[p_f["is_12"]].copy()
    raw23_f = cl_f[p_f["is_23"]].copy()
    raw12_t = cl_t[p_t["is_12"]].copy()

    # Load cached 5m bars for ArchA_Rule4_V232
    sub_a1 = cl_f[p_f["m_a1"]]
    d2i_f = {d: i for i, d in enumerate(cal_f)}
    need_5m = set()
    for c6, bd, ed in zip(sub_a1["c6"], sub_a1["dt"], sub_a1["simp_exit_date"]):
        i0, i1 = d2i_f.get(bd), d2i_f.get(ed)
        if i0 is not None:
            for k in range(i0, min(len(cal_f), (i1 if i1 is not None else i0 + 1) + 1)):
                need_5m.add((c6, cal_f[k]))
    rom_f = {(c6, dc["dates"][i]): float(dc["open_raw"][i]) for c6, dc in dc_f.items() for i in range(len(dc["dates"]))}
    b5m_f = l5.load_5m_for_pairs(need_5m, rom_f, max_dt="2026-12-03", allow_baostock=False)
    print(f"[5m] ArchA_Rule4 full coverage: {len(b5m_f)}/{len(need_5m)} pairs", flush=True)

    specs = [
        ("ArchA_Rule4_Simple2", "m_a1", "amt_prio", raw12_f, 8, "simp"),
        ("ArchA_Rule4_V232", "m_a1", "amt_prio", raw12_f, 14, "v232"),
        ("ArchA_SC4_Simple2", "m_a3", "sc_a4", raw12_f, 10, "simp"),
        ("ArchB_SC4_Simple2", "m_b1", "sc_b4", raw12_f, 10, "simp"),
        ("ArchC_Bare_P3_P8", "m_c1", "amt_prio", raw23_f, 5, "simp"),
        ("ArchC_Amt3_Sw2", "m_c2", "amt_prio", raw23_f, 7, "simp"),
        ("Sleeve_A1_B1", None, "prio_a1_b1", raw12_f, 14, "simp"),
        ("Sleeve_A3_B1", None, "prio_a3_b1", raw12_f, 15, "simp"),
    ]

    results: dict[str, Any] = {}
    best_slots: dict[str, pd.DataFrame] = {}
    print("\n================ SINGLE-SHOT VAULT UNLOCK (2021-2026) ================", flush=True)
    for nm, mk, pk, rb, dof, em in specs:
        mask_f = (p_f["m_a1"] | p_f["m_b1"]) if nm == "Sleeve_A1_B1" else ((p_f["m_a3"] | p_f["m_b1"]) if nm == "Sleeve_A3_B1" else p_f[mk])
        mask_t = (p_t["m_a1"] | p_t["m_b1"]) if nm == "Sleeve_A1_B1" else ((p_t["m_a3"] | p_t["m_b1"]) if nm == "Sleeve_A3_B1" else p_t[mk])

        res_f = aud.eval_frozen_model(nm, cl_f, mask_f, p_f[pk], rb, cal_f, c300_f, dof, exit_prefix=em, b5m=b5m_f, daily_by_code=dc_f)
        res_t = aud.eval_frozen_model(nm, cl_t, mask_t, p_t[pk], raw12_t if rb is raw12_f else cl_t[p_t["is_23"]].copy(), cal_t, c300_t, dof, exit_prefix=em, b5m=b5m_f, daily_by_code=dc_t)

        drift = aud.check_truncation_drift(res_f["sl_df"], res_t["sl_df"], exit_col=f"{em}_exit_date", ret_col=f"{em}_ret_030")
        best_slots[nm] = res_f["sl_df"]

        s30 = res_f["r30"]["slot"]
        e30 = res_f["r30"]["daily_ew"]
        s80 = res_f["r80"]["slot"]
        print(f"\n[{nm}] DOF={dof} pool={res_f['n_pool']} slot={res_f['n_slot']} (N/D={res_f['n_over_dof_slot']:.2f}) drift={drift:.1e}", flush=True)
        print(f"  IS_21_24   (30b slot): {_fmt_epoch(s30.get('IS_21_24'))}", flush=True)
        print(f"  VAULT_2526 (30b slot): {_fmt_epoch(s30.get('VAULT_25_26'))} | csi300_ex={s30['VAULT_25_26']['excess_pp']:+.1f}pp", flush=True)
        print(f"  VAULT_2526 (30b ew  ): {_fmt_epoch(e30.get('VAULT_25_26'))} | sel_ew={e30['VAULT_25_26']['sel_alpha_ew_pp'] or 0:+.2f}pp", flush=True)
        print(f"  VAULT_2526 (80b slot): {_fmt_epoch(s80.get('VAULT_25_26'))} | FULL(80b): m={s80['FULL']['mean_pct'] or 0:+.2f}%,nav={s80['FULL']['nav']:.2f}x", flush=True)
        print(f"  Y2025/Y2026/Q4 (slot): Y25={s30['Y2025']['mean_pct'] or 0:+.2f}%(n={s30['Y2025']['n']}) | Y26={s30['Y2026']['mean_pct'] or 0:+.2f}%(n={s30['Y2026']['n']}) | Q4={s30.get('Q4_2026',{}).get('mean_pct') or 0:+.2f}%(n={s30.get('Q4_2026',{}).get('n',0)})", flush=True)

        results[nm] = {
            "tuned_dof": dof, "exit_mode": em,
            "n_pool": res_f["n_pool"], "n_slot": res_f["n_slot"],
            "n_over_dof_slot": res_f["n_over_dof_slot"], "n_over_dof_pool": res_f["n_over_dof_pool"],
            "truncation_drift": drift,
            "r30": res_f["r30"], "r80": res_f["r80"],
        }

    # Robustness: LOO + Perturbation + Cliff + CSCV PBO
    print("\n================ STEP 4 ROBUSTNESS AUDIT (LOO / PERT / CLIFF / PBO) ================", flush=True)
    loo = rob.run_loo_ablation_archA(cl_f, p_f, raw12_f, cal_f, c300_f)
    rob_res = rob.run_perturbation_and_cliff(cl_f, cl_t, cal_t, cal_f, raw12_f, c300_f)

    for k, rows in loo.items():
        print(f"\n--- LOO Ablation: {k} ---", flush=True)
        for r in rows:
            print(f"  {r['variant']:18s} | n={r['n_slot']:3d} | IS={r['is_mean']:+5.2f}%(ex3={r['is_ex3']:+5.2f}) | VAULT={r['vault_mean']:+5.2f}%(ex3={r['vault_ex3']:+5.2f},nav={r['vault_nav']:.2f}x) | FULL={r['full_mean']:+5.2f}%({r['full_nav']:.2f}x)", flush=True)

    print("\n--- Perturbation / Cliff / IS-PBO Summary ---", flush=True)
    a1r = rob_res["ArchA_Rule4"]
    print(f"  ArchA_Rule4: pert_pass={a1r['perturbation_pass_rate']:.3f} | max_param_jump={a1r['max_param_neighbor_jump_pp']:.2f}pp | IS_PBO={a1r['pbo_is']['pbo']:.3f}", flush=True)
    a3r = rob_res["ArchA_SC4"]
    print(f"  ArchA_SC4  : pert_pass={a3r['perturbation_pass_rate']:.3f} | max_cum_cliff={a3r['cliff']['max_cum_step_pp']:.2f}pp | Sp={a3r['cliff']['spearman']} | IS_PBO={a3r['pbo_is']['pbo']:.3f}", flush=True)

    # Save audit outputs
    (CACHE_DIR / "step4_vault_results.json").write_text(
        json.dumps({"models": results, "loo": loo, "robustness": rob_res, "elapsed_sec": round(time.time() - t0, 2)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    pickle.dump(best_slots, open(CACHE_DIR / "best_slot_trades.pkl", "wb"))
    print(f"\n[Step 4 DONE in {time.time() - t0:.1f}s] Saved step4_vault_results.json & best_slot_trades.pkl", flush=True)


if __name__ == "__main__":
    main()
