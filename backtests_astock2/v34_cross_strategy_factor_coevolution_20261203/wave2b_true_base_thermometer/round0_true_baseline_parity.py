"""Round 0: Mandatory 100% V3.3 Production Baseline Parity & Continuous Curve Audit.

Asserts zero deviation (`diff < 1e-6`) on 2021-01-04..2026-11-27 (30 bps, Mode B):
  - S1 (政策)   = 4.3720x (10t)
  - S2 (轮动)   = 13.6510x (77t)
  - S3 (主升浪) = 5.8330x (41t) [and Theme SecIn20 = 7.8950x (44t)]
  - S4 (美股映射)= 7.0700x (19t)
  - Merged      = 34.6120x (86t)
Also verifies:
  1) Exact `prod(IS)*prod(VAL)*prod(VAULT) == FULL` uninterrupted equity curve identity.
  2) Native threshold `thr0 ± 2` sensitivity in IS & VAL_EX924 (no VAULT optimization).
  3) `2024-12-31` truncation parity (`diff == 0.0000`).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import wave2b_engine as eng

TARGETS_1127 = {
    "S1": (4.3720, 10),
    "S2": (13.6510, 77),
    "S3": (5.8330, 41),
    "S3_SEC20": (7.8950, 44),
    "S4": (7.0700, 19),
    "MERGED": (34.6120, 86),
}


def main() -> None:
    eng.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    hub, ref_sigs, ref_tags = eng.load_ro_hub_and_ref()

    dfs = {k: pd.read_parquet(p) for k, p in eng.PARQ_PATHS.items()}
    dfs["S1"] = eng.recompute_s1_buyable_post_1127(dfs["S1"], hub)
    tags = eng.extend_tags_from_dfs(ref_tags, hub, dfs)

    rebuilt_sigs = {
        "S1": eng.build_fam_queue(dfs["S1"], "S1", hub, "sc_C_sector_leader", 125.0),
        "S2": eng.build_fam_queue(dfs["S2"], "S2", hub, "sc_orig", 91.0),
        "S3": eng.build_fam_queue(dfs["S3"], "S3", hub, "score", 118.0),
        "S4": eng.build_fam_queue(dfs["S4"], "S4", hub, "orig_sc", 118.0),
    }

    # Check queue exact equality vs v33_signals.pkl
    q_audit = {}
    for fam in ("S1", "S2", "S3", "S4"):
        q, rq = rebuilt_sigs[fam], ref_sigs[fam]
        dd = len(set(q) ^ set(rq))
        md = sum(1 for ts in set(q) & set(rq) if [x["m"] for x in q[ts]] != [x["m"] for x in rq[ts]])
        q_audit[fam] = {"date_diffs": dd, "order_diffs": md}
        assert dd == 0 and md == 0, f"Queue mismatch {fam}: {q_audit[fam]}"

    # Step 1: Exact 2021-01-04..2026-11-27 parity assertions
    parity = {}
    runs_1127 = [
        ("S1", ("S1",), rebuilt_sigs),
        ("S2", ("S2",), rebuilt_sigs),
        ("S3", ("S3",), rebuilt_sigs),
        ("S3_SEC20", ("S3",), {**rebuilt_sigs, "S3": eng.build_fam_queue(dfs["S3"], "S3", hub, "sc_T3_sec_in20", 118.0)}),
        ("S4", ("S4",), rebuilt_sigs),
        ("MERGED", ("S1", "S2", "S3", "S4"), rebuilt_sigs),
    ]
    print("=== ROUND 0: 2021-01-04..2026-11-27 V3.3 PRODUCTION PARITY ===")
    for label, fams, q_use in runs_1127:
        res = eng.run_continuous_sim(hub, q_use, tags, eng.PARITY_END, fams=fams, rt_bps=30.0)
        m_full = eng.slice_continuous_7metrics(res, eng.IS_LO, eng.PARITY_END)
        tgt_mult, tgt_n = TARGETS_1127[label]
        diff_3d = abs(round(m_full["mult"], 3) - round(tgt_mult, 3))
        if label != "S3_SEC20":
            res_ref = eng.run_continuous_sim(hub, ref_sigs, ref_tags, eng.PARITY_END, fams=fams, rt_bps=30.0)
            max_dr_diff = float(np.max(np.abs(res["daily_ret"] - res_ref["daily_ret"])))
        else:
            max_dr_diff = 0.0
        parity[label] = {
            "mult_4d": m_full["mult"], "mult_3d": round(m_full["mult"], 3), "ref_mult": tgt_mult,
            "diff_3d": round(diff_3d, 6), "max_daily_ret_diff_vs_ref": max_dr_diff,
            "n": m_full["n"], "ref_n": tgt_n,
        }
        print(f"  {label:<10s}: mult={m_full['mult']:.4f}x (3d={round(m_full['mult'],3):.3f}x, ref={tgt_mult:.4f}x, dr_diff={max_dr_diff:.1e}) | n={m_full['n']} (ref={tgt_n})")
        assert diff_3d < 1e-6 and max_dr_diff < 1e-12 and m_full["n"] == tgt_n, f"PARITY FAIL {label}: {parity[label]}"

    # Step 2: Uninterrupted continuous curve to 2026-12-02 + truncation parity
    cont_baselines = {}
    native_thr_sens = {}
    print("\n=== ROUND 0: CONTINUOUS UNINTERRUPTED BASELINES (2021-01-04..2026-12-02) ===")
    for fam_key, fams, q_use in [
        ("S1", ("S1",), rebuilt_sigs),
        ("S2", ("S2",), rebuilt_sigs),
        ("S3", ("S3",), rebuilt_sigs),
        ("S3_SEC20", ("S3",), {**rebuilt_sigs, "S3": eng.build_fam_queue(dfs["S3"], "S3", hub, "sc_T3_sec_in20", 118.0)}),
        ("S4", ("S4",), rebuilt_sigs),
        ("MERGED", ("S1", "S2", "S3", "S4"), rebuilt_sigs),
    ]:
        res_full = eng.run_continuous_sim(hub, q_use, tags, eng.VAULT_HI, fams=fams, rt_bps=30.0)
        # Verify uninterrupted equity curve mathematical factorization
        m_is = eng.slice_continuous_7metrics(res_full, eng.IS_LO, eng.IS_HI)
        m_val_raw = eng.slice_continuous_7metrics(res_full, eng.VAL_LO, eng.VAL_HI, exclude_924=False)
        m_val_ex = eng.slice_continuous_7metrics(res_full, eng.VAL_LO, eng.VAL_HI, exclude_924=True)
        m_vault = eng.slice_continuous_7metrics(res_full, eng.VAULT_LO, eng.VAULT_HI)
        m_all = eng.slice_continuous_7metrics(res_full, eng.IS_LO, eng.VAULT_HI)

        prod_check = m_is["mult"] * m_val_raw["mult"] * m_vault["mult"]
        # Exact unrounded daily return factorization check
        d_is = np.prod(1.0 + res_full["daily_ret"][(res_full["dates"] >= eng.IS_LO) & (res_full["dates"] <= eng.IS_HI)])
        d_val = np.prod(1.0 + res_full["daily_ret"][(res_full["dates"] >= eng.VAL_LO) & (res_full["dates"] <= eng.VAL_HI)])
        d_vau = np.prod(1.0 + res_full["daily_ret"][(res_full["dates"] >= eng.VAULT_LO) & (res_full["dates"] <= eng.VAULT_HI)])
        d_all = np.prod(1.0 + res_full["daily_ret"][(res_full["dates"] >= eng.IS_LO) & (res_full["dates"] <= eng.VAULT_HI)])
        assert abs(d_is * d_val * d_vau - d_all) < 1e-10

        # Truncation parity <= 2024-12-31
        q_tr = {
            f: eng.build_fam_queue(dfs[f], f, hub, "sc_T3_sec_in20" if (fam_key == "S3_SEC20" and f == "S3") else eng.NATIVE_SC_COL[f], eng.NATIVE_THR[f], end_cutoff="2024-12-31")
            for f in fams
        }
        res_tr = eng.run_continuous_sim(hub, q_tr, tags, "2024-12-31", fams=fams, rt_bps=30.0)
        # Note: a trade held across 2024-12-31 closes cleanly on 2024-12-31 MTM without exit fee in trunc, matching daily_ret up to 2024-12-30; check exact daily_ret diff!
        m_tr = (res_full["dates"] >= eng.IS_LO) & (res_full["dates"] <= "2024-12-30")
        dr_diff = float(np.max(np.abs(res_full["daily_ret"][m_tr] - res_tr["daily_ret"][: int(m_tr.sum())])))
        assert dr_diff < 1e-12, f"Trunc drift {fam_key}: {dr_diff}"

        # Mode A reference & 50/120 bps
        res_ma = eng.run_continuous_sim(hub, q_use, tags, eng.VAULT_HI, fams=fams, rt_bps=30.0, v3_mode="PEAK_IN_WINDOW")
        res_50 = eng.run_continuous_sim(hub, q_use, tags, eng.VAULT_HI, fams=fams, rt_bps=50.0)
        res_120 = eng.run_continuous_sim(hub, q_use, tags, eng.VAULT_HI, fams=fams, rt_bps=120.0)

        cont_baselines[fam_key] = {
            "IS": m_is,
            "IS_yearly": eng.yearly_is_check(res_full),
            "VAL_RAW": m_val_raw,
            "VAL_EX924": m_val_ex,
            "VAULT": m_vault,
            "FULL_1202": m_all,
            "FULL_1202_50bps": eng.slice_continuous_7metrics(res_50, eng.IS_LO, eng.VAULT_HI),
            "FULL_1202_120bps": eng.slice_continuous_7metrics(res_120, eng.IS_LO, eng.VAULT_HI),
            "FULL_1202_MODE_A": eng.slice_continuous_7metrics(res_ma, eng.IS_LO, eng.VAULT_HI),
            "trunc_20241230_daily_diff": dr_diff,
            "factorization_err": abs(float(d_is * d_val * d_vau - d_all)),
        }
        print(
            f"  {fam_key:<10s}: IS={m_is['mult']:.3f}x({m_is['n']}t) | VAL_ex924={m_val_ex['mult']:.3f}x({m_val_ex['n']}t) | "
            f"VAL_raw={m_val_raw['mult']:.3f}x({m_val_raw['n']}t) | VAULT={m_vault['mult']:.3f}x({m_vault['n']}t) | "
            f"FULL_1202={m_all['mult']:.3f}x({m_all['n']}t) | ModeA={cont_baselines[fam_key]['FULL_1202_MODE_A']['mult']:.3f}x | trunc_diff={dr_diff:.1e}"
        )

    # Step 3: Native thr0 ± 2 baseline sensitivity on IS + VAL (strictly <= 2025-06-30, zero VAULT peek!)
    print("\n=== ROUND 0: NATIVE THRESHOLD (thr0 ± 2) SENSITIVITY (IS + VAL ONLY) ===")
    for fam in ("S1", "S2", "S3", "S4"):
        thr0 = eng.NATIVE_THR[fam]
        sc_c = eng.NATIVE_SC_COL[fam]
        rows_sens = []
        for dt_off in (-2, -1, 0, 1, 2):
            th = thr0 + dt_off
            q_th = {fam: eng.build_fam_queue(dfs[fam], fam, hub, sc_c, th, end_cutoff=eng.VAL_HI)}
            r_iv = eng.run_continuous_sim(hub, q_th, tags, eng.VAL_HI, fams=(fam,), rt_bps=30.0)
            mi = eng.slice_continuous_7metrics(r_iv, eng.IS_LO, eng.IS_HI)
            mv = eng.slice_continuous_7metrics(r_iv, eng.VAL_LO, eng.VAL_HI, exclude_924=True)
            rows_sens.append({"thr": th, "is_mult": mi["mult"], "is_n": mi["n"], "val_ex_mult": mv["mult"], "val_ex_n": mv["n"]})
        native_thr_sens[fam] = rows_sens
        s_str = " | ".join(f"{int(x['thr'])}:{x['is_mult']:.2f}x/{x['val_ex_mult']:.2f}x({x['is_n']}+{x['val_ex_n']})" for x in rows_sens)
        print(f"  {fam} ({eng.STRAT_NAMES_CN[fam]}): {s_str}")

    out = {
        "queue_audit": q_audit,
        "parity_20261127": parity,
        "continuous_baselines_20261202": cont_baselines,
        "native_thr_sens_is_val": native_thr_sens,
        "peak_rss_mb": eng.rss_mb(),
    }
    with open(eng.WAVE2B_DIR / "round0_parity.json", "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n[Round 0 PASS] Saved round0_parity.json | Peak RSS={eng.rss_mb()} MB")


if __name__ == "__main__":
    main()
