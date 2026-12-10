#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2b_check_f016_f018.py — Inspect F016 3to4 2025-26 LHB sparsity + Gate4, and F018 Gate 5 plateau."""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _common_critic as cc  # noqa: E402
import _gate5_builder as gb  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _fm_pit_audit as pa  # noqa: E402
import _w4a_builder as wb  # noqa: E402
import run_wave5b_audit as w5  # noqa: E402
import step1_h7_s43_abn_filters as h7  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402


def main() -> None:
    t0 = time.time()
    g4_16 = pd.read_csv(cc.SIM / "backtests_astock/rd_tgb30_grand_distill_20261210/astock3_track/F016/gate4_ortho.csv")
    print("=== F016 GATE 4 TOP CORRELATIONS ===")
    print(g4_16.head(12).to_string(index=False))
    print("=== F016 GATE 4 VS 3to4 COLUMNS ===")
    print(g4_16[g4_16["strategy"] == "3to4"].head(10).to_string(index=False))

    d34 = pickle.load(open(cc.W2A_DIR / "_cache/w2a_3to4_data.pkl", "rb"))
    df34 = d34["df_all"].copy()
    tp = set(zip(df34["dt"].astype(str).str[:10], df34["c6"].astype(str).str.zfill(6)))
    sfc, lus = cc.build_lu_all(["F016", "F018"], target_pairs=tp)

    # Check LHB Lasa coverage across years on 3to4 candidates and full sfc 3to4
    sfc["yr"] = sfc["date"].str[:4]
    sfc_f16 = cc.load_plugin("F016").compute_sfc_factor(sfc)
    m34_sfc = (sfc_f16["mkt"].isin(["SH10", "SZ10"])) & (~sfc_f16["is_st"].fillna(False)) & (sfc_f16["streak"] >= 3)
    print("\n=== SFC >=3-BOARD LHB LASA COVERAGE BY YEAR ===")
    for yr, g in sfc_f16[m34_sfc].groupby("yr"):
        print(f"  {yr}: n={len(g)} t1_lasa>0={(g['t1_lasa_pct']>0).mean()*100:.1f}% hi12={(g['t1_lasa_hi12']>=1).sum()} ({(g['t1_lasa_hi12']>=1).mean()*100:.1f}%)")

    df34["t1_lasa_pct"] = [lus["F016"].get((str(r.dt)[:10], str(r.c6).zfill(6)), {}).get("t1_lasa_pct", 0.0) for r in df34.itertuples()]
    sc34 = df34["base_sc"].to_numpy(float) - df34["f_T17_to_out"].to_numpy(float)
    df34["sc_s44"] = sc34
    df34["yr"] = df34["dt"].str[:4]
    bm = df34["bmask"].to_numpy(bool) & df34["can_buy"].to_numpy(bool) & (sc34 >= 90.0)
    print("\n=== W2A 3to4 S4.4 QUALIFIED (>=90 & bmask & can_buy) BY EPOCH ===")
    for lbl, m_ep in [("21-24", df34["dt"] < "2025-01-01"), ("2025", (df34["dt"] >= "2025-01-01") & (df34["dt"] < "2026-01-01")), ("2026", df34["dt"] >= "2026-01-01")]:
        sub = df34[bm & m_ep]
        hi = sub[sub["t1_lasa_pct"] >= 12.0]
        print(f"  {lbl}: n_qual={len(sub)}, t1_lasa>=12 n={len(hi)}")
        if not hi.empty:
            print(hi[["dt", "c6", "name", "sc_s44", "t1_lasa_pct", "net_ret_080"]].to_string(index=False))

    # F018 Gate 5 plateau check (REV_-2, -3, -4, -5, -6 on 4x and REV_-3, -6 on 6x)
    raw_pit = pa.recompute_causal_sfc_tables()
    zdjk_fn = pa.make_strict_zdjk_checker(pa.load_zdjk_records())
    comp = wb.load_w4a_bundle()
    assets, cal_all = comp["assets"], raw_pit["cal_all"]
    prev_all = {cal_all[i]: cal_all[i - 1] for i in range(1, len(cal_all))}
    enr = pa.enrich_missing_pit_features([
        comp["pack"]["d30_9"], comp["pack"]["d80_9"], pd.DataFrame(comp["o34_d"][0]),
        pd.DataFrame(comp["o34_d"][1]), pd.DataFrame(comp["o45_h"][0]), pd.DataFrame(comp["o45_h"][1]),
    ], prev_all, raw_pit["ice_3d_max"])
    comp["pack"]["d30_9"], comp["pack"]["d80_9"] = enr[0], enr[1]
    comp["o34_d"] = (enr[2].to_dict("records"), enr[3].to_dict("records"))
    comp["o45_h"] = (enr[4].to_dict("records"), enr[5].to_dict("records"))

    w3_d80 = comp["w3a"]["modes"]["kpl_zsxq_fixed"]["d80"]
    tp4 = set(zip(comp["pack"]["l4"]["dt"].astype(str).str[:10], comp["pack"]["l4"]["c6"].astype(str).str.zfill(6))) | set(zip(w3_d80["buy_date"].astype(str).str[:10], w3_d80["code6"].astype(str).str.zfill(6)))
    _, lus18 = cc.build_lu_all(["F018"], target_pairs=tp4)
    lu18 = lus18["F018"]

    cal_h = [d for d in cal_all if "2021-11-16" <= d <= "2024-12-31"]
    cal_l = [d for d in assets["cal_full"] if "2025-02-13" <= d <= "2026-12-03"]
    cfg_h = wb.cfg_full(s6_u5_abn12_p14=False, s7_u6_5ban_lt22t=False)
    cfg_l = wb.cfg_full(s6_u5_abn12_p14=False)
    b_h30, pm_h, sp_h = w5._build_2124_df(comp, cfg_h, "030", "2021-11-16")
    b_h80, _, _ = w5._build_2124_df(comp, cfg_h, "080", "2021-11-16")
    b_l30, pm_l, sp_l = wb.build_step_dfs(comp, cfg_l, "TrackB_Tier0_SZ", "030")
    b_l80, _, _ = wb.build_step_dfs(comp, cfg_l, "TrackB_Tier0_SZ", "080")
    non20_h30, non20_h80 = b_h30[~b_h30["sid"].isin(wb.RANGLU_SIDS)].copy(), b_h80[~b_h80["sid"].isin(wb.RANGLU_SIDS)].copy()
    non20_l30, non20_l80 = b_l30[~b_l30["sid"].isin(wb.RANGLU_SIDS)].copy(), b_l80[~b_l80["sid"].isin(wb.RANGLU_SIDS)].copy()
    rb_h80 = fe.run_daybyday_forward_mirror(assets, b_h80, s2b.make_custom_rank_key(pm_h, "s4_default", sp_h), cal_h, prev_all, raw_pit["hs300_map"], "080", ice_3d_map=raw_pit["ice_3d_max"])
    rb_l80 = fe.run_daybyday_forward_mirror(assets, b_l80, s2b.make_custom_rank_key(pm_l, "s4_default", sp_l), cal_l, prev_all, raw_pit["hs300_map"], "080", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=raw_pit["mkt_amt_t"], ice_3d_map=raw_pit["ice_3d_max"])

    def _filt20(df20: pd.DataFrame) -> pd.DataFrame:
        is_l14 = df20["sid"].isin(["s_20cm_l1_lowopen", "s_20cm_l4_v11"]).to_numpy(bool)
        d = df20[~(is_l14 & (df20["sw2_max_stk"].fillna(0.0).to_numpy(float) >= 4.0))].copy()
        return d[~h7.build_filter_mask(d, wb.W1_RULES, True)].copy()

    import step2_gate5_audit as g5a
    prows, pdiffs = [], []
    for kcol, w in [("t1_blowoff_4x", -2.0), ("t1_blowoff_4x", -3.0), ("t1_blowoff_4x", -4.0), ("t1_blowoff_4x", -5.0), ("t1_blowoff_4x", -6.0), ("t1_blowoff_6x", -3.0), ("t1_blowoff_6x", -6.0)]:
        tag = f"F018:{kcol}_{int(w)}"
        fn = g5a._make_delta_fn(lu18, lambda d, kc=kcol, wt=w: wt if float(d.get(kc, 0.0)) >= 1.0 else 0.0)
        vh30 = pd.concat([non20_h30, _filt20(gb.build_2124_20cm_custom(comp, 0.0030, "2021-11-16", None, 70.0, fn))], ignore_index=True)
        vh80 = pd.concat([non20_h80, _filt20(gb.build_2124_20cm_custom(comp, 0.0080, "2021-11-16", None, 70.0, fn))], ignore_index=True)
        vl30 = pd.concat([non20_l30, gb.build_2526_20cm_custom(comp, "030", None, 70.0, fn)], ignore_index=True)
        vl80 = pd.concat([non20_l80, gb.build_2526_20cm_custom(comp, "080", None, 70.0, fn)], ignore_index=True)
        prows.append(g5a._eval_var_epoch(tag, "M2_Hist9S", False, cal_h, "2021-11-16", "2024-12-31", b_h80, rb_h80, vh30, vh80, pm_h, sp_h, assets, prev_all, raw_pit, zdjk_fn, pdiffs))
        prows.append(g5a._eval_var_epoch(tag, "M3_Live2Y", True, cal_l, "2025-02-13", "2026-12-03", b_l80, rb_l80, vl30, vl80, pm_l, sp_l, assets, prev_all, raw_pit, zdjk_fn, pdiffs))
    dp = pd.DataFrame(prows)
    dp.to_csv(cc.OUT_DIR / "f018_gate5_plateau.csv", index=False)
    print(f"\n=== F018 GATE 5 PLATEAU ({time.time() - t0:.1f}s) ===")
    print(dp[["tag", "epoch", "n", "nav80x", "mdd%", "y25_80x", "oos26_80x", "drop_n", "add_n", "casc_n", "direct_net_mult", "stripCasc_80x", "stripCasc_26x"]].to_string(index=False))


if __name__ == "__main__":
    main()
