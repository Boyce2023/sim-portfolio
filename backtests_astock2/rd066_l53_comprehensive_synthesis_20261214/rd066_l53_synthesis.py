import os, sys; assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
"""RD066: Comprehensive L5.3 Single-Line Synthesis (Anti-Overextension Trio + PIT ZSXQ + L2->L1 + D1/D2)."""

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import importlib.util
import json
import time
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock2/rd066_l53_comprehensive_synthesis_20261214"
RD064_DIR = SIM / "backtests_astock2/rd064_wave_leader_engine_20261214"
sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(SIM / "backtests_astock2/rd062_mainline_master_l52_20261214"))
sys.path.insert(0, str(SIM / "l51_factor_lab"))
sys.path.insert(0, str(SIM / "l51_factor_lab/track3_replacement"))
sys.path.insert(0, str(SIM / "backtests_astock2/l50_ground_up_20261209"))

import stage2_small_reassembly_and_new_branches as s2  # noqa: E402
import l50_referee as ref  # noqa: E402
import rd066_features as f66  # noqa: E402
import rd066_eval as e66  # noqa: E402
import rd066_mod_c as c66  # noqa: E402
import rd066_specs as sp66  # noqa: E402

_w04_spec = importlib.util.spec_from_file_location("w04", RD064_DIR / "04_wave_elo_strategy_backtest.py")
w04 = importlib.util.module_from_spec(_w04_spec)
_w04_spec.loader.exec_module(w04)


def build_l53_bundle(df_all: pd.DataFrame, amt_map: dict[str, float], cutoff: str) -> dict[str, Any]:
    """Build strictly causal L5.3 baseline + all RD066 PIT features up to `cutoff`."""
    df_c = df_all[df_all["date"].astype(str) <= cutoff].sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    assert not any(str(c).endswith(".BJ") for c in df_c["code6"]), "ZERO .BJ VIOLATION"
    for col in df_c.columns:
        assert not col.startswith(("pe_", "pb_", "ps_", "pcf_", "roe", "roa", "eps", "revenue", "profit", "fund_cnt_qoq")), f"Forbidden col: {col}"
    px = ref._get_px(cutoff)
    assert not any(str(t).endswith(".BJ") for t in px["tickers"]), "ZERO .BJ IN PX"

    b52 = w04.exp_lib.build_exact_l52_base(df_c, px, cutoff)
    elo, awh, ign = w04.load_pit_upstream(cutoff)
    ta = w04.build_track_a_features(df_c, elo, awh, amt_map)
    l53_veto = (ta["mkt"] >= 13000.0) & (ta["miss_s"] >= 2.0)
    sc53 = w04.exp_lib.apply_l52_variant(df_c, b52, veto_mask=l53_veto, branch_target="NONPOL", mode="non_bumping")
    i1_cut = int(np.searchsorted(px["dates"], cutoff, side="right")) - 1
    l53_top1, *_ = ref._pick_and_sort_pool(df_c, sc53, b52["hd"], None, None, -2.0, 4.5, 95.0, b52["tr"], b52["tie"], b52["veto"], i1_cut)

    rel_d = f66.build_causal_r120_and_rel(df_c, px, cutoff)
    zs_p15 = f66.build_pit_zsxq_features(px, cutoff, pit_mode="pub15")
    zs_eod = f66.build_pit_zsxq_features(px, cutoff, pit_mode="eod")
    l1_pr = f66.build_l2_l1_probe_map(cutoff)
    fv = f66.align_zsxq_and_probes_to_df(df_c, px, rel_d, zs_p15, zs_eod, l1_pr, ta, elo, amt_map)
    return {
        "df": df_c, "px": px, "b52": b52, "sc53": sc53, "l53_top1": l53_top1,
        "l53_veto": l53_veto, "fv": fv, "elo": elo, "awh": awh, "ign": ign,
        "rel_d": rel_d, "zs_p15": zs_p15, "zs_eod": zs_eod, "l1_pr": l1_pr,
    }


def run_collinearity_and_universality(b: dict[str, Any]) -> dict[str, Any]:
    """DEV25 collinearity vs L5.3 ZSXQ/M5a/atoms + bucketed return universality on L5.3_ELIG & HYG."""
    df, fv, sc53 = b["df"], b["fv"], b["sc53"]
    ds = fv["ds_str"]
    hyg = (df["buyable_t1o"].to_numpy() == 1) & (df["tox_90d_t1_0925"].to_numpy() == 0) & (df["reg_risk_10d"].to_numpy() == 0) & (df["t1_open_gap_pct"].between(-2.0, 4.5).to_numpy())
    elig = hyg & (sc53 >= 95.0)
    in_z = ds >= "2025-05-15"

    # Collinearity against L5.3 existing ZSXQ & M5a & tech atoms
    m5a_flag = (in_z & (df["zsxq_cnt30"].fillna(0).to_numpy() > 25.0)).astype(np.float64)
    old_atoms = {
        "l53_zsxq_cnt30": df["zsxq_cnt30"].fillna(0).to_numpy(np.float64),
        "l53_zsxq_gap": df["zsxq_gap"].fillna(99).to_numpy(np.float64),
        "l53_zsxq_90": df["zsxq_90"].fillna(0).to_numpy(np.float64),
        "l53_m5a_flag": m5a_flag,
        "ret3": df["ret3"].fillna(0).to_numpy(np.float64),
        "ret20": df["ret20"].fillna(0).to_numpy(np.float64),
        "ret60": df["ret60"].fillna(0).to_numpy(np.float64),
        "real_turn_20d": fv["real_turn_20d"],
        "u_elo": fv["u_elo"],
    }
    new_f = {
        "fast_onset_mkt": fv["fast_onset_mkt"], "rel_r120_l1": fv["rel_r120_l1"], "turn20_over10": fv["turn20_over10"],
        "zp15_cnt30": fv["zp15_cnt30"], "zp15_breadth30": fv["zp15_breadth30"], "zp15_surge60": fv["zp15_surge60"],
        "zp15_cons": fv["zp15_cons"], "zeod_cons": fv["zeod_cons"],
    }
    corr_rows = []
    for n_k, nv in new_f.items():
        pm = (hyg & in_z) if n_k.startswith("z") else hyg
        pm_el = (elig & in_z) if n_k.startswith("z") else elig
        for o_k, ov in old_atoms.items():
            for p_lbl, p_m in [("DEV25_HYG", pm), ("L53_ELIG", pm_el)]:
                m = p_m & np.isfinite(nv) & np.isfinite(ov)
                if m.sum() >= 30 and np.std(nv[m]) > 1e-9 and np.std(ov[m]) > 1e-9:
                    r = float(np.corrcoef(nv[m], ov[m])[0, 1])
                    if abs(r) >= 0.25 or (n_k.startswith("z") and o_k.startswith("l53_")):
                        corr_rows.append({"new_feat": n_k, "old_atom": o_k, "pool": p_lbl, "pearson_r": round(r, 4)})
    return {"collinearity": corr_rows, "n_elig_dev25": int(elig.sum()), "n_elig_zsxq": int((elig & in_z).sum())}


def _dev25_composite_rank(r: dict[str, Any], b: dict[str, Any]) -> float:
    """Strictly DEV25 composite selection score (ZERO 2026 peeking)."""
    if r.get("nD", 0) < 100:
        return -999.0
    s_is = r["IS_EW80"] / max(b["IS_EW80"], 1e-6)
    s_vl = r["VAL_EW80"] / max(b["VAL_EW80"], 1e-6)
    s_1s = r["DEV25_1S80"] / max(b["DEV25_1S80"], 1e-6)
    s_2s = r["DEV25_2S80"] / max(b["DEV25_2S80"], 1e-6)
    s_mc = r["MC50_80_Med"] / max(b["MC50_80_Med"], 1e-6)
    return 0.25 * s_is + 0.25 * s_vl + 0.20 * s_1s + 0.15 * s_2s + 0.15 * s_mc


def run_phase1_dev25(df_all: pd.DataFrame, amt_map: dict[str, float]) -> dict[str, Any]:
    """Phase 1: Strict DEV25 (<= 2025-12-31) screening & freezing (ZERO 2026 data loaded)."""
    t0 = time.time()
    print("\n=== PHASE 1: STRICT DEV25 (<= 2025-12-31) SCREENING & FREEZING ===", flush=True)
    b_dev = build_l53_bundle(df_all, amt_map, e66.DEV_CUT)
    col_res = run_collinearity_and_universality(b_dev)
    print(f"[DEV25 Bundle] n_elig={col_res['n_elig_dev25']} n_elig_zsxq={col_res['n_elig_zsxq']} corr_rows={len(col_res['collinearity'])}")
    for cr in col_res["collinearity"][:15]:
        print(f"  [COLLIN] {cr['new_feat']:16s} vs {cr['old_atom']:16s} ({cr['pool']:9s}): r={cr['pearson_r']:+.4f}")

    ev = e66.FastL53Evaluator(b_dev["df"], b_dev["b52"], b_dev["sc53"], b_dev["px"], e66.DEV_CUT)
    base_d = {k: v for k, v in ev.base_res.items() if not k.startswith("_")}
    base_d.update({"Table": "L53_DEV25", "Mod": "BASE", "Fam": "BASE", "Mode": "base", "Branch": "ALL", "dev_score": 1.0})
    print(f"[DEV25 L5.3 BASE] nD={base_d['nD']} IS80={base_d['IS_EW80']:.2f}x VAL80={base_d['VAL_EW80']:.2f}x DEV80={base_d['DEV25_EW80']:.2f}x 2S80={base_d['DEV25_2S80']:.2f}x 1S80={base_d['DEV25_1S80']:.2f}x MC50={base_d['MC50_80_Med']:.2f}x")

    specs = sp66.build_l53_experiment_specs()
    spec_map = {s["name"]: s for s in specs}
    dev_rows: list[dict[str, Any]] = [base_d]
    for sp in specs:
        d_vec = sp["delta_fn"](b_dev["fv"], 1.0, 1.0) if sp["delta_fn"] else None
        v_vec = sp["veto_fn"](b_dev["fv"], 1.0) if sp["veto_fn"] else None
        sc_n, tr_n = e66.apply_l53_variant(
            b_dev["df"], b_dev["b52"], b_dev["sc53"], b_dev["l53_top1"],
            delta=d_vec, veto_mask=v_vec, branch_target=sp["branch"], mode=sp["mode"],
            equalize_tr=sp["eq_tr"], l53_nb_veto_mask=b_dev["l53_veto"],
        )
        rv = ev.eval_variant(sp["name"], sc_n, tr_n)
        rd = {k: v for k, v in rv.items() if not k.startswith("_")}
        rd.update({
            "Table": "L53_DEV25", "Mod": sp["mod"], "Fam": sp["fam"],
            "Mode": sp["mode"], "Branch": sp["branch"],
            "dev_score": round(_dev25_composite_rank(rd, base_d), 4),
        })
        dev_rows.append(rd)
    dev_df = pd.DataFrame(dev_rows)

    # Freeze top candidates strictly from DEV25 (plus canonical prompt probes)
    frozen_l53 = ["L53_BASELINE"]
    for mod_nm in ("MOD_A", "MOD_B", "MOD_C1", "MOD_D1", "MOD_D2", "SYNTH"):
        sub = dev_df[(dev_df["Mod"] == mod_nm) & (dev_df["diff_days"] >= 2)].sort_values("dev_score", ascending=False)
        for nm in sub["Spec"].head(3).tolist():
            if nm not in frozen_l53:
                frozen_l53.append(nm)
    # For MOD_B specifically also freeze top by DEV_ZSXQ_EW80 (since ZSXQ only covers 2025-02..12)
    sub_zb = dev_df[(dev_df["Mod"] == "MOD_B") & (dev_df["diff_days"] >= 1)].sort_values(["DEV_ZSXQ_EW80", "dev_score"], ascending=False)
    for nm in sub_zb["Spec"].head(3).tolist():
        if nm not in frozen_l53:
            frozen_l53.append(nm)

    canon = [
        "A_FO_MKT_RR_W3_ALL", "A_T20_RR_A8_ALL", "A_T20_GT10_NB_ALLMKT_ALL", "A_T20_GT10_NB_GE13T_NONPOL",
        "A_REL120_RR_W3_ALL", "A_TRIO_RR_W4_A8_ALL", "A_TRIO_UC_W4_A8_ALL",
        "B_CONS_zp15_RR_W3_ALL", "B_CONS_zeod_RR_W3_ALL", "B_HISG_UNEXT_zp15_RR_P5", "B_HISG_UNEXT_zp15_RESCUE_P5",
        "B_WEAK_BR2_NB_zp15_ALL", "B_WEAK_SURGE_NB_zp15_ALL",
        "C1_l1_p_early_CORE_AO_RR_ALL", "C1_l1_p_pb_CORE_AO_RR_ALL",
        "D1_TIER_ELO_RR", "D1_TIER_ELO_AO_RR", "D1_TIER_ELO_AO_ZS_RR", "D1_T12_STRONG_RR_EQTR",
        "D2_REDUCE_IS20_5_RESCUE", "D2_REDUCE_IS20_5_RR", "D2_10CM_T1_MISS0_P6_RESCUE",
        "D2_10CM_T1_MISS0_P6_RR", "D2_10CM_T12_MISS0_P6_RESCUE",
        "SYN_D1_TIER_AO_ZS_PLUS_10CM_T1_P6", "SYN_D1_T12_STRONG_PLUS_10CM_T12_P6", "SYN_RR_D1_D2_A_B",
    ]
    for nm in canon:
        if nm in spec_map and nm not in frozen_l53:
            frozen_l53.append(nm)

    # Module C2 DEV25 evaluation (both full universe and panel-PB)
    beta_map_dev = {str(r.date): (float(r.ew_dd20), float(r.ew_r5)) for r in b_dev["df"][["date", "ew_dd20", "ew_r5"]].drop_duplicates("date").itertuples(index=False)}
    t2_dev_row, _ = c66.eval_t2_v2_baseline(b_dev["df"], b_dev["px"], b_dev["fv"], amt_map, e66.DEV_CUT)
    t2_dev_row["Table"] = "C2_DEV25"
    print(f"[DEV25 T2_V2 BASE] nD={t2_dev_row['nD']} DEV25_EW80={t2_dev_row['DEV25_EW80']:.2f}x 1S80={t2_dev_row['DEV25_1S80']:.2f}x")

    cand_dev = c66.build_c2_full_universe(e66.DEV_CUT, b_dev["px"], b_dev["elo"], b_dev["awh"], b_dev["ign"], b_dev["rel_d"], b_dev["zs_p15"], amt_map, beta_map_dev)
    c2_grid = [
        (f"C2_{pc.upper()}_{sm}_{bm}_{int(myi//1000)}T_{hb}D_{exm[:3].upper()}", pc, sm, bm, myi, hb, exm)
        for pc in ("p_early", "p_top3", "p_pb")
        for sm in ("PB_AO", "FAST_AO", "ELO_AO_LEAD")
        for bm, myi in [("DD6R5", 13000.0), ("DD6R5", 17000.0)]
        for hb in (5, 10, 15, 20)
        for exm in ("l52_trail", "close_n")
        if not (sm == "ELO_AO_LEAD" and pc != "p_early")
        if not (exm == "close_n" and hb in (5, 15))
    ]
    c2_dev_rows, _ = c66.run_c2_specs(cand_dev, b_dev["px"], e66.DEV_CUT, c2_grid)
    c2_panel_grid = [
        (f"C2PAN_{pc.upper()}_{int(myi//1000)}T_{hb}D_{exm[:3].upper()}", pc, myi, hb, exm)
        for pc in ("l1_p_early", "l1_p_pb", "l1_p_top3")
        for myi in (13000.0, 17000.0)
        for hb in (5, 10, 15, 20)
        for exm in ("l52_trail", "close_n")
        if not (exm == "close_n" and hb in (5, 15))
    ]
    c2_pan_dev_rows, _ = c66.eval_c2_panel_pb(b_dev["df"], b_dev["px"], b_dev["fv"], amt_map, e66.DEV_CUT, c2_panel_grid)
    for r in c2_dev_rows + c2_pan_dev_rows:
        r["Table"] = "C2_DEV25"
    c2_dev_df = pd.DataFrame([t2_dev_row] + c2_dev_rows + c2_pan_dev_rows)

    # Freeze top C2 specs strictly on DEV25 (ensuring coverage across 5d/10d/15d/20d)
    frozen_c2: list[tuple[str, ...]] = []
    seen_c2: set[str] = set()
    for hb in (5, 10, 15, 20):
        sub_c = pd.DataFrame(c2_dev_rows)
        sub_h = sub_c[(sub_c["HoldD"] == hb) & (sub_c["nD"] >= 25)].sort_values("DEV25_EW80", ascending=False)
        for nm in sub_h["Spec"].head(2).tolist():
            if nm not in seen_c2:
                seen_c2.add(nm)
                cfg = next(x for x in c2_grid if x[0] == nm)
                frozen_c2.append(("FULL_MKT",) + cfg)
    frozen_c2_pan: list[tuple[str, ...]] = []
    seen_pan: set[str] = set()
    for hb in (5, 10, 15, 20):
        sub_p = pd.DataFrame(c2_pan_dev_rows)
        sub_h = sub_p[(sub_p["HoldD"] == hb) & (sub_p["nD"] >= 25)].sort_values("DEV25_EW80", ascending=False)
        for nm in sub_h["Spec"].head(2).tolist():
            if nm not in seen_pan:
                seen_pan.add(nm)
                cfg = next(x for x in c2_panel_grid if x[0] == nm)
                frozen_c2_pan.append(cfg)

    del b_dev, ev, cand_dev
    gc.collect()
    print(f"[PHASE 1 DONE in {time.time()-t0:.1f}s] Frozen L53={len(frozen_l53)} | Frozen C2={len(frozen_c2)} | Frozen C2_Panel={len(frozen_c2_pan)}", flush=True)
    return {
        "dev_df": dev_df, "c2_dev_df": c2_dev_df, "collinearity": col_res["collinearity"],
        "frozen_l53": frozen_l53, "frozen_c2": [x[1:] for x in frozen_c2], "frozen_c2_pan": frozen_c2_pan,
    }


def verify_truncation_all(df_all: pd.DataFrame, b_full: dict[str, Any], amt_map: dict[str, float]) -> dict[str, Any]:
    """Verify exact 0.0 drift on 2024-12-31 full pipeline truncation & 2025-12-31 ZSXQ truncation."""
    b_t24 = build_l53_bundle(df_all, amt_map, e66.TRUNC_CUT)
    m_24 = b_full["df"]["date"].astype(str).str[:10].to_numpy() <= e66.TRUNC_CUT
    drifts_24: dict[str, float] = {}
    sc_f = np.where(b_full["sc53"][m_24] > -1e8, b_full["sc53"][m_24], -999.0)
    sc_t = np.where(b_t24["sc53"] > -1e8, b_t24["sc53"], -999.0)
    drifts_24["sc53"] = float(np.max(np.abs(sc_f - sc_t)))
    for k in ("r120", "rel_r120_l1", "rel_r120_l2", "fast_onset_mkt", "fast_onset_trk", "turn20_over10", "l1_p_top3", "l1_p_early", "l1_p_pb", "is_t1", "u_elo"):
        a = np.nan_to_num(b_full["fv"][k][m_24].astype(np.float64), nan=-999.0)
        b = np.nan_to_num(b_t24["fv"][k].astype(np.float64), nan=-999.0)
        drifts_24[k] = float(np.max(np.abs(a - b)))

    # 2025-12-31 ZSXQ physical truncation check (both pub15 & eod)
    px_25 = ref._get_px(e66.DEV_CUT)
    T_25 = len(px_25["dates"])
    zs_p15_25 = f66.build_pit_zsxq_features(px_25, e66.DEV_CUT, pit_mode="pub15")
    zs_eod_25 = f66.build_pit_zsxq_features(px_25, e66.DEV_CUT, pit_mode="eod")
    drifts_z25 = {}
    for k in ("cnt_30d", "bull_30d", "surge60", "surge90", "breadth_30d"):
        drifts_z25[f"p15_{k}"] = float(np.max(np.abs(b_full["zs_p15"][k][:T_25].astype(np.float64) - zs_p15_25[k].astype(np.float64))))
        drifts_z25[f"eod_{k}"] = float(np.max(np.abs(b_full["zs_eod"][k][:T_25].astype(np.float64) - zs_eod_25[k].astype(np.float64))))

    max24 = max(drifts_24.values())
    max25 = max(drifts_z25.values())
    assert max24 == 0.0 and max25 == 0.0, f"TRUNC DRIFT VIOLATION: 2024={drifts_24} 2025={drifts_z25}"
    print(f"[TRUNC_ZERO_DRIFT_PASS] trunc24_max={max24:.1e} trunc25_zsxq_max={max25:.1e}", flush=True)
    del b_t24, zs_p15_25, zs_eod_25
    gc.collect()
    return {"trunc24_max_drift": max24, "trunc25_zsxq_max_drift": max25, "details_24": drifts_24, "details_25": drifts_z25}


def run_phase2_unbox_and_verify(df_all: pd.DataFrame, amt_map: dict[str, float], p1: dict[str, Any]) -> dict[str, Any]:
    """Phase 2: Single Blind 2026 OOS Unboxing + Joint50 + Trunc24/25 + a_daily Spot Check."""
    t0 = time.time()
    print("\n=== PHASE 2: SINGLE BLIND 2026 OOS UNBOXING (<= 2026-12-02) ===", flush=True)
    b_fu = build_l53_bundle(df_all, amt_map, e66.FULL_END)
    ev = e66.FastL53Evaluator(b_fu["df"], b_fu["b52"], b_fu["sc53"], b_fu["px"], e66.FULL_END)

    # Assert exact L5.3 parity vs RD065 verified baseline
    base_u = {k: v for k, v in ev.base_res.items() if not k.startswith("_")}
    base_u.update({"Table": "L53_UNBOX", "Mod": "BASE", "Fam": "BASE", "Mode": "base", "Branch": "ALL"})
    assert base_u["nD"] == 243 and abs(base_u["FULL_EW80"] - 153.02) < 0.05 and abs(base_u["FULL_1S80"] - 448.52) < 0.05, f"L5.3 parity fail: {base_u}"
    print(f"[L5.3 PARITY PASS] nD={base_u['nD']} EW30/80/120={base_u['FULL_EW30']}/{base_u['FULL_EW80']}/{base_u['FULL_EW120']} 2S80={base_u['FULL_2S80']} 1S30/80/120={base_u['FULL_1S30']}/{base_u['FULL_1S80']}/{base_u['FULL_1S120']} 1S_Ex3_30/80={base_u['FULL_1S30_Ex3']}/{base_u['FULL_1S80_Ex3']} OOS26_EW80={base_u['OOS26_EW80']} 1S30={base_u['OOS26_1S30']}")

    specs = sp66.build_l53_experiment_specs()
    spec_map = {s["name"]: s for s in specs}
    unbox_rows: list[dict[str, Any]] = [base_u]
    sc_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {"L53_BASELINE": (b_fu["sc53"], b_fu["b52"]["tr"])}

    for nm in p1["frozen_l53"]:
        if nm == "L53_BASELINE":
            continue
        sp = spec_map[nm]
        d_vec = sp["delta_fn"](b_fu["fv"], 1.0, 1.0) if sp["delta_fn"] else None
        v_vec = sp["veto_fn"](b_fu["fv"], 1.0) if sp["veto_fn"] else None
        sc_n, tr_n = e66.apply_l53_variant(
            b_fu["df"], b_fu["b52"], b_fu["sc53"], b_fu["l53_top1"],
            delta=d_vec, veto_mask=v_vec, branch_target=sp["branch"], mode=sp["mode"],
            equalize_tr=sp["eq_tr"], l53_nb_veto_mask=b_fu["l53_veto"],
        )
        sc_cache[nm] = (sc_n, tr_n)
        rv = ev.eval_variant(nm, sc_n, tr_n)
        rd = {k: v for k, v in rv.items() if not k.startswith("_")}
        rd.update({"Table": "L53_UNBOX", "Mod": sp["mod"], "Fam": sp["fam"], "Mode": sp["mode"], "Branch": sp["branch"]})
        unbox_rows.append(rd)
        print(f"[{sp['mod']:6s}] {nm:38s} | DEV={rd['DEV25_EW80']:6.2f}x H1={rd['26H1_EW80']:4.2f}x JUL={rd['26_07_EW80']:4.2f}x A12={rd['26_0812_EW80']:4.2f}x O26={rd['OOS26_EW80']:4.2f}x | FU80={rd['FULL_EW80']:6.2f}x 2S80={rd['FULL_2S80']:5.2f}x 1S80={rd['FULL_1S80']:6.2f}x Ex3={rd['FULL_1S80_Ex3']:6.2f}x MC50={rd['MC50_80_Med']:5.1f}x")
    # Unbox Module C2 (T2_V2 baseline + frozen full-market C2 + frozen panel-PB C2)
    beta_map_fu = {str(r.date): (float(r.ew_dd20), float(r.ew_r5)) for r in b_fu["df"][["date", "ew_dd20", "ew_r5"]].drop_duplicates("date").itertuples(index=False)}
    t2_u_row, _ = c66.eval_t2_v2_baseline(b_fu["df"], b_fu["px"], b_fu["fv"], amt_map, e66.FULL_END)
    t2_u_row["Table"] = "C2_UNBOX"
    assert abs(t2_u_row["FULL_EW80"] - 2.79) < 0.05 and abs(t2_u_row["OOS26_EW80"] - 1.57) < 0.05, f"T2_V2 parity fail: {t2_u_row}"
    print(f"[T2_V2 PARITY PASS] FULL 30/80/120={t2_u_row['FULL_EW30']}/{t2_u_row['FULL_EW80']}/{t2_u_row['FULL_EW120']} Ex3={t2_u_row['FULL_EW80_Ex3']} 1S80={t2_u_row['FULL_1S80']} OOS26={t2_u_row['OOS26_EW80']} JUL={t2_u_row['26_07_EW80']}")

    cand_fu = c66.build_c2_full_universe(e66.FULL_END, b_fu["px"], b_fu["elo"], b_fu["awh"], b_fu["ign"], b_fu["rel_d"], b_fu["zs_p15"], amt_map, beta_map_fu)
    c2_u_rows, _ = c66.run_c2_specs(cand_fu, b_fu["px"], e66.FULL_END, p1["frozen_c2"])
    c2_pan_u_rows, _ = c66.eval_c2_panel_pb(b_fu["df"], b_fu["px"], b_fu["fv"], amt_map, e66.FULL_END, p1["frozen_c2_pan"])
    for r in c2_u_rows + c2_pan_u_rows:
        r["Table"] = "C2_UNBOX"
        print(f"[C2_UNBOX] {r['Spec']:34s} | nD={r['nD']:3d} DEV={r['DEV25_EW80']:5.2f}x | H1={r['26H1_EW80']:4.2f}x JUL={r['26_07_EW80']:4.2f}x A12={r['26_0812_EW80']:4.2f}x O26={r['OOS26_EW80']:4.2f}x | FU30/80/120={r['FULL_EW30']}/{r['FULL_EW80']}/{r['FULL_EW120']} Ex3={r['FULL_EW80_Ex3']} 1S80={r['FULL_1S80']}")

    # 2024-12-31 & 2025-12-31 physical truncation zero-drift proof
    trunc_res = verify_truncation_all(df_all, b_fu, amt_map)

    # Joint50 (+-10% simultaneous perturbation) on L5.3 baseline + top DEV25-frozen candidates (strictly chosen via DEV25 dev_score)
    j50_targets = ["L53_BASELINE"]
    dev_df = p1["dev_df"]
    for mod_nm in ("MOD_A", "MOD_B", "MOD_D1", "MOD_D2", "SYNTH"):
        best_m = dev_df[(dev_df["Mod"] == mod_nm) & (dev_df["diff_days"] >= 2)].sort_values("dev_score", ascending=False)["Spec"].head(1).tolist()
        for nm in best_m:
            if nm not in j50_targets:
                j50_targets.append(nm)

    j50_rows = []
    spot_checks = {}
    swaps_2026 = {}
    for nm in j50_targets:
        if nm == "L53_BASELINE":
            sfn = lambda fv, sc_pre, sc53, ws, ts: (sc53, b_fu["b52"]["tr"])
        else:
            sp = spec_map[nm]
            def sfn(fv, sc_pre, sc53, ws, ts, _sp=sp):
                b_tmp = {**b_fu["b52"], "sc_pre_l52": sc_pre, "sc_l52": sc53}
                t1_tmp, *_ = ref._pick_and_sort_pool(b_fu["df"], sc53, b_fu["b52"]["hd"], None, None, -2.0, 4.5, 95.0, b_fu["b52"]["tr"], b_fu["b52"]["tie"], b_fu["b52"]["veto"], b_fu["b52"]["i1_cut"])
                dv = _sp["delta_fn"](fv, ws, ts) if _sp["delta_fn"] else None
                vv = _sp["veto_fn"](fv, ts) if _sp["veto_fn"] else None
                nb_v = (fv["mkt"] >= 13000.0 * ts) & (fv["miss_s"] >= 2.0)
                return e66.apply_l53_variant(b_fu["df"], b_tmp, sc53, t1_tmp, delta=dv, veto_mask=vv, branch_target=_sp["branch"], mode=_sp["mode"], equalize_tr=_sp["eq_tr"], l53_nb_veto_mask=nb_v)

        j_res = e66.eval_joint50_l53(b_fu["df"], b_fu["b52"], b_fu["px"], b_fu["fv"], lambda fv, ts: (fv["mkt"] >= 13000.0 * ts) & (fv["miss_s"] >= 2.0), sfn, e66.FULL_END, n_runs=50)
        j50_rows.append({"Table": "JOINT50", "Spec": nm, **j_res})
        print(f"[JOINT50] {nm:38s} | {j_res}", flush=True)
        if nm != "L53_BASELINE":
            sc_u, tr_u = sc_cache[nm]
            spot_checks[nm] = e66.spot_check_a_daily_l53(b_fu["df"], b_fu["sc53"], sc_u, tr_u, b_fu["b52"], b_fu["px"], e66.FULL_END, top_k=5)
            swaps_2026[nm] = e66.extract_2026_swaps(b_fu["df"], b_fu["sc53"], sc_u, tr_u, b_fu["b52"], b_fu["fv"], b_fu["px"], e66.FULL_END)
            max_sd = max([x["abs_diff"] for x in spot_checks[nm]], default=0.0)
            print(f"[SPOT_CHECK_ADAILY] {nm:36s} | n={len(spot_checks[nm])} max_abs_diff={max_sd:.2e} swaps26={len(swaps_2026[nm])}")
    # Quick 5d-hold ablation on low-fund (fund_cnt < 8) candidates inside L5.3 (evaluated cleanly on DEV25 & FULL)
    fc_fu = b_fu["df"]["fund_cnt"].fillna(0).to_numpy(np.float64)
    hd_y5 = np.where(fc_fu < 8.0, 5, b_fu["b52"]["hd"]).astype(np.int16)
    ev_y5 = e66.FastL53Evaluator(b_fu["df"], {**b_fu["b52"], "hd": hd_y5}, b_fu["sc53"], b_fu["px"], e66.FULL_END)
    y5_row = {k: v for k, v in ev_y5.base_res.items() if not k.startswith("_")}
    y5_row.update({"Table": "L53_UNBOX", "Mod": "YOUZI_5D", "Fam": "HOLD_5D", "Mode": "hold_5d_fc_lt8", "Branch": "ALL", "Spec": "L53_YOUZI_FC_LT8_HOLD5D"})
    unbox_rows.append(y5_row)
    print(f"[YOUZI_5D_ABL] nD={y5_row['nD']} DEV={y5_row['DEV25_EW80']:.2f}x O26={y5_row['OOS26_EW80']:.2f}x FULL={y5_row['FULL_EW80']:.2f}x 1S80={y5_row['FULL_1S80']:.2f}x")

    # Forensics on named 2026 stocks (whether D1/D2/SYNTH picked 603667/603009/688629 & replaced 高测/帝尔/睿创)
    named_targets = ["五洲新春", "北特科技", "华丰科技", "高测股份", "帝尔激光", "睿创微纳"]
    forensic_2026: dict[str, Any] = {}
    df26 = b_fu["df"][b_fu["df"]["date"].astype(str) >= e66.OOS26_LO]
    for nm_stk in named_targets:
        sub_s = df26[df26["name"].astype(str).str.contains(nm_stk, na=False)]
        if sub_s.empty:
            forensic_2026[nm_stk] = {"in_df26": 0}
            continue
        idxs_s = sub_s.index.to_numpy()
        sc53_s = b_fu["sc53"][idxs_s]
        cands_ge95 = int((sc53_s >= 95.0).sum())
        max_sc53 = float(np.max(sc53_s)) if len(sc53_s) else -1e9
        max_sc_pre = float(np.max(b_fu["b52"]["sc_pre_l52"][idxs_s]))
        picked_in = {}
        for k_nm, (sc_k, tr_k) in sc_cache.items():
            if k_nm in ("L53_BASELINE", *j50_targets, "D1_T12_STRONG_RR", "D1_T12_STRONG_RR_EQTR", "D2_REDUCE_IS20_5_RESCUE", "D2_10CM_T1_MISS0_P6_RESCUE", "D2_10CM_T12_MISS0_P6_RESCUE", "SYN_D1_TIER_AO_ZS_PLUS_10CM_T1_P6", "SYN_D1_T12_STRONG_PLUS_10CM_T12_P6", "SYN_RR_D1_D2_A_B"):
                t1_k, *_ = ref._pick_and_sort_pool(b_fu["df"], sc_k, b_fu["b52"]["hd"], None, None, -2.0, 4.5, 95.0, tr_k, b_fu["b52"]["tie"], b_fu["b52"]["veto"], b_fu["b52"]["i1_cut"])
                hits = [str(b_fu["px"]["dates"][et]) for et, r0 in t1_k.items() if str(b_fu["px"]["dates"][et]) >= e66.OOS26_LO and r0 in set(idxs_s)]
                picked_in[k_nm] = hits
        forensic_2026[nm_stk] = {
            "code6": str(sub_s["code6"].iloc[0]), "in_df26": len(sub_s),
            "sc53_ge95_cnt": cands_ge95, "max_sc53": round(max_sc53, 2), "max_sc_pre_l52": round(max_sc_pre, 2),
            "picked_2026_dates": {k: v for k, v in picked_in.items() if v},
        }
    print("[FORENSICS_2026_NAMED]", json.dumps(forensic_2026, ensure_ascii=False))

    all_dfs = [
        p1["dev_df"], pd.DataFrame(unbox_rows), p1["c2_dev_df"],
        pd.DataFrame([t2_u_row] + c2_u_rows + c2_pan_u_rows), pd.DataFrame(j50_rows),
    ]
    out_csv = pd.concat(all_dfs, ignore_index=True)
    out_csv.to_csv(OUT_DIR / "rd066_results.csv", index=False, encoding="utf-8-sig")

    audit = {
        "truncation": trunc_res,
        "collinearity": p1["collinearity"],
        "spot_checks": spot_checks,
        "swaps_2026": swaps_2026,
        "forensic_2026_named": forensic_2026,
        "frozen_l53": p1["frozen_l53"],
        "frozen_c2": [list(x) for x in p1["frozen_c2"]],
        "frozen_c2_pan": [list(x) for x in p1["frozen_c2_pan"]],
    }
    (OUT_DIR / "rd066_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SAVED] {OUT_DIR / 'rd066_results.csv'} & rd066_audit.json ({time.time()-t0:.1f}s)")
    return {"unbox": unbox_rows, "c2_unbox": [t2_u_row] + c2_u_rows + c2_pan_u_rows, "j50": j50_rows, "audit": audit}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_all = pd.read_parquet(SIM / "backtests_astock2/l50_ground_up_20261209/l50_master_panel_2021_2026.parquet")
    mr_amt = pd.read_parquet(SIM / "data/feature_store/mainline_reflexivity_pit.parquet", columns=["trade_date", "mkt_amt_yi"]).drop_duplicates("trade_date")
    amt_map = dict(zip(mr_amt["trade_date"].astype(str).str[:10], mr_amt["mkt_amt_yi"].astype(float)))
    p1 = run_phase1_dev25(df_all, amt_map)
    run_phase2_unbox_and_verify(df_all, amt_map, p1)


if __name__ == "__main__":
    main()
