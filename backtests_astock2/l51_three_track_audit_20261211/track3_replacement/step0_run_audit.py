#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_run_audit.py — Run Step 0: exact parity, NF01..NF13 Gate 0 seasonality, & 13xAtom collinearity (IS+VAL)."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

from track3_common import ROOT, L50_DIR, ref, rext, s4a, st2_ref, eval_dev25
from step0_verify_baseline_and_nf_gate0 import CACHE_DIR, OUT_DIR, build_and_cache_step0, compute_avm_pair
from l51_layer_builder import build_l51_modular


def season12_spread(months: pd.Series, cond: np.ndarray) -> float:
    s = pd.Series(cond.astype(float)).groupby(months.values).mean()
    return round(float(s.max() - s.min()), 4) if len(s) == 12 else 9.99


def main() -> None:
    df, feat = build_and_cache_step0(force=False)
    # 1. Full 2021-2026 parity check: s4a vs build_l51_modular
    px_all = ref._get_px("2026-12-02")
    bun_all = s4a.build_pit_bundle(df, px_all, "2026-12-02", s4a.build_m2_seesaw_pit(px_all, "2026-12-02"), s4a.build_m3_resid_pit(px_all, "2026-12-02"))
    sp_s4a = s4a.apply_spec(df, bun_all, "L5_CORE_CLEAN")
    avm, prev_avm = compute_avm_pair(df)
    c6 = (sp_s4a["br"] != "POL") & (prev_avm < 1.5) & (avm >= 1.8)
    sc_s4a = np.where(c6, -1e9, sp_s4a["sc"])
    sp_mod = build_l51_modular(df, feat, bun_all)
    m_v = (sc_s4a > -1e8) | (sp_mod["sc"] > -1e8)
    max_diff = float(np.max(np.abs(sc_s4a[m_v] - sp_mod["sc"][m_v])))
    assert max_diff < 1e-4, f"Modular L51 mismatch: {max_diff}"

    r_full = rext.evaluate_strategy_ext(df, sp_mod["sc"], sp_mod["hd"], tier_vec=sp_mod["tr"], tie_vec=sp_mod["tie"], px=px_all, end_date="2026-12-02")
    e80_full = st2_ref.eval_80bps_extras(df, sp_mod["sc"], sp_mod["hd"], sp_mod["tr"], sp_mod["tie"], None, px_all, "2026-12-02")
    print(f"PARITY FULL max_diff={max_diff:.2e} | nD={r_full['EW_Top1']['FULL_30']['n']} EW_FU={r_full['EW_Top1']['FULL_30']['mult']} "
          f"EW80={e80_full['EW80_FU']} EW120={r_full['EW_Top1']['FULL_120']['mult']} 2S={r_full['TwoSlot']['30bps']['FULL']['mult']} "
          f"Act1S={r_full['MC50_Perturb5']['FULL']['Actual_Start0']} Ex3={r_full['MC50_Perturb5']['FULL']['Actual_Start0_Ex3']} "
          f"OOS26={r_full['MC50_Perturb5']['OOS26']['Actual_Start0']} P5Med={r_full['MC50_Perturb5']['FULL']['Perturb5_Med']} P5P10={r_full['MC50_Perturb5']['FULL']['Perturb5_P10']}")

    # 2. Freeze strict IS+VAL (<= 2025-12-31) baseline
    m_dev = df["date"].astype(str).to_numpy() <= "2025-12-31"
    df_dev, feat_dev = df.loc[m_dev].reset_index(drop=True), feat.loc[m_dev].reset_index(drop=True)
    px_dev = ref._get_px("2025-12-31")
    bun_dev = s4a.build_pit_bundle(df_dev, px_dev, "2025-12-31", s4a.build_m2_seesaw_pit(px_dev, "2025-12-31"), s4a.build_m3_resid_pit(px_dev, "2025-12-31"))
    sp_dev = build_l51_modular(df_dev, feat_dev, bun_dev)
    dev_base = eval_dev25(df_dev, px_dev, sp_dev["sc"], sp_dev["hd"], sp_dev["tr"], sp_dev["tie"], None, run_mc=True, run_80=True)
    print("DEV25 BASE:", json.dumps(dev_base))
    (CACHE_DIR / "dev25_baseline.json").write_text(json.dumps(dev_base, indent=2))

    # 3. Gate 0 Seasonality & Coverage on IS+VAL (excl 924, non-ROT sc0 >= 80 pool)
    d_str = df_dev["date"].astype(str)
    excl924 = ~((d_str >= "2024-09-24") & (d_str <= "2024-10-10"))
    pool_m = excl924.to_numpy() & (feat_dev["sc0"].fillna(-1e9).to_numpy() >= 80.0) & (feat_dev["br0_f5a"].fillna("") != "ROT").to_numpy()
    mo = d_str.str[5:7].loc[pool_m]
    nf_cols = [c for c in feat_dev.columns if c.startswith("NF")]
    l51_p = sp_dev["sc"] >= 95.0
    l51_m = excl924.to_numpy() & l51_p

    # 4. Collinearity Matrix: 13 New x All Existing L5.1 Atoms (IS+VAL sc0>=80 non-ROT & L5.1>=95)
    zs_w = d_str.to_numpy() >= "2025-05-15"
    atoms = pd.DataFrame({
        "M1a_STRICT_KICK": ((sp_dev["br"] == "POL") & (df_dev["abps"] < 3.5) & (((df_dev["brok_cnt_90d"] == 0) & (df_dev["fund_full_cnt"] < 30)) | (zs_w & ((df_dev["zsxq_gap"] > 14) | (df_dev["zsxq_cnt30"] < 3))))).astype(float),
        "M1_GT180_PEN3": ((sp_dev["br"] == "POL") & (df_dev["amt_yi"] > 180.0)).astype(float),
        "M4a_SV30": ((sp_dev["br"] == "US") & ((bun_dev["sv_org_30d"] >= 20) | (bun_dev["sv_cnt_30d"] >= 2))).astype(float),
        "M4b_BT60": ((sp_dev["br"] == "POL") & (bun_dev["bt_inst_rfm_pct_60d"] > 0.5)).astype(float),
        "M5a_C25": (zs_w & (df_dev["zsxq_cnt30"] > 25)).astype(float),
        "L48_ZSXQ_SIL": (zs_w & ((df_dev["zsxq_gap"] > 14) | (df_dev["zsxq_cnt30"] < 3))).astype(float),
        "L48_BR_B0": (df_dev["brok_cnt_90d"] == 0).astype(float),
        "L48_PB_LHBI": (df_dev["lhb_inst_cnt60"] >= 1).astype(float),
        "L48_CR350": np.clip((df_dev["fund_full_cnt"] - 350.0) / 200.0, 0.0, 1.0),
        "L48_PM_NH": df_dev["pm_nh"].fillna(0.0).to_numpy(float),
        "C6_NONPOL_V1D": ((sp_dev["br"] != "POL") & (feat_dev["_prev_avm"] < 1.5) & (feat_dev["_avm"] >= 1.8)).astype(float),
        "L41_FUND_CNT": df_dev["fund_cnt"].fillna(0.0).to_numpy(float),
        "L41_FUND_FULL": df_dev["fund_full_cnt"].fillna(0.0).to_numpy(float),
        "L41_T2_T4": df_dev["t2_dual_t4"].fillna(0.0).to_numpy(float),
        "L41_ABPS": df_dev["abps"].fillna(0.0).to_numpy(float),
        "L41_INST_1D": df_dev["lhb_inst_1d"].fillna(0.0).to_numpy(float),
        "L41_LASA_1D": df_dev["lhb_lasa_1d"].fillna(0.0).to_numpy(float),
        "L41_REAL_TURN": df_dev["real_turn"].fillna(0.0).to_numpy(float),
        "L41_DIST_MA20": df_dev["dist_ma20"].fillna(0.0).to_numpy(float),
        "L46_W4A_BUW": df_dev["fine_sub_buw"].fillna(0.0).to_numpy(float),
        "L41_ZT20": df_dev["zt_cnt_20d"].fillna(0.0).to_numpy(float),
    })
    rows = []
    for nf in nf_cols:
        v_p = feat_dev.loc[pool_m, nf].to_numpy(float)
        thr = float(np.nanmedian(v_p)) if len(np.unique(v_p)) > 3 else 0.5
        s12 = season12_spread(mo, v_p > thr if thr < v_p.max() else v_p >= thr)
        rec = {"nf": nf, "nan_pct": round(float(np.isnan(v_p).mean() * 100), 3), "s12_spread": s12}
        best_a, best_r = "", 0.0
        for ac in atoms.columns:
            r_el = float(pd.Series(v_p).corr(pd.Series(atoms.loc[pool_m, ac].to_numpy(float))))
            r_l5 = float(pd.Series(feat_dev.loc[l51_m, nf].to_numpy(float)).corr(pd.Series(atoms.loc[l51_m, ac].to_numpy(float))))
            rec[f"el_{ac}"] = round(r_el, 3) if np.isfinite(r_el) else 0.0
            rec[f"l5_{ac}"] = round(r_l5, 3) if np.isfinite(r_l5) else 0.0
            if np.isfinite(r_el) and abs(r_el) > abs(best_r):
                best_r, best_a = r_el, ac
        rec["top_corr_atom"], rec["top_corr_r"] = best_a, round(best_r, 3)
        rows.append(rec)
    col_df = pd.DataFrame(rows)
    col_df.to_csv(CACHE_DIR / "collinearity_13new_vs_l51_atoms_isval.csv", index=False)
    print("\n=== GATE 0 SEASONALITY + TOP COLLINEARITY (IS+VAL sc0>=80) ===")
    print(col_df[["nf", "nan_pct", "s12_spread", "top_corr_atom", "top_corr_r"]].to_string(index=False))


if __name__ == "__main__":
    main()
