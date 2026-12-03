"""Step 2: Strictly IS-Only (2021-01-04..2023-12-31) Factor Atlas & Thermometer 5-Engine Anatomy.

Zero VAULT access (reads ONLY `pool_{fam}_isval.parquet` filtered strictly to `<= 2023-12-31`).
Builds `factor_atlas_200plus.csv` (400+ PIT factors with explicit Layer A vs Layer B tags & IS ICs)
and `is_thermometer_anatomy.json` revealing strategy-specific positive/anti/failed factor behavior.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import wave2b_engine as eng

CACHE_DIR = eng.CACHE_DIR
WAVE2B_DIR = eng.WAVE2B_DIR

HOLD_DAYS = {"S1": 40, "S2": 10, "S3": 10, "S4": 20}
BOUNDARY_LO = {"S1": 115.0, "S2": 89.0, "S3": 112.0, "S4": 112.0}

FOCUS_THERM_FACTORS = [
    # M1 Pioneer
    "thm_m1_has_t0_zt", "thm_m1_zt_1d", "thm_m1_pion_sh_1d", "thm_m1_pion_sweet_4_22",
    "thm_m1_early_turn_1d", "thm_m1_early35_1d", "thm_m1_early_no_siphon", "thm_m1_big_yizi_1d",
    "thm_m1_max_board_1d",
    # M1X Cross & Anti-Mainline Heat
    "thm_m1x_20cm_1d", "thm_m1x_lb2_1d", "thm_m1x_lb3_1d", "thm_m1x_lb3_3d",
    "thm_cs_same_theme_promo2", "thm_cs_same_theme_20cm_zt", "thm_cs_same_theme_hd_brk",
    "thm_cs_high_nuke_cnt", "thm_cs_in_fangong_5d",
    # M2 Dead Narrative & Spring
    "thm_m2_sw2_news_minus_px", "thm_m2_dead_narrative_sw2", "thm_m2_dead_ir_sw2",
    "thm_m2_dead_any_sw2", "thm_m2_spring_sw2", "thm_m2_dead_narrative_sub",
    # M3 Lifecycle & Cold (>90d vs 8-35d Dormant)
    "thm_m3_awake_strict", "thm_m3_awake_loose", "thm_m3_climax_cont",
    "thm_m3_old_cold_gt90", "thm_m3_dormant_8_35", "thm_u3_stage_early", "thm_u3_stage_dormant",
    "thm_u3_stage_climax",
    # Flash Dedup 7d (Layer A <= 15:00 & Layer B T+1 09:25)
    "thm_fn_stk_24h_novel", "thm_fn_fresh_burst", "thm_fn_stale_rehash",
    "t1o_fn_stk_24h_novel", "t1o_fn_fresh_burst", "t1o_fn_stale_rehash",
    # M4 Auction & US Overnight (Layer A T0 vs Layer B T+1)
    "thm_t0_auc_peer_open_avg", "thm_t0_auc_peer_nuke", "thm_t0_us_drop_lt3",
    "t1o_m4_peer_open_avg", "t1o_m4_peer_yizi_cnt", "t1o_m4_peer_nuke", "t1o_m4_peer_overheat_gt45",
    "t1o_m4_self_minus_peer_gap",
    "t1o_us_1d_ret", "t1o_us_s4_1d", "t1o_us_drop_lt3",
    "t1o_us_drop_x_low_open", "t1o_us_drop_x_high_open", "t1o_us_strong_20d",
    # T 17:30 LHB (Layer B) vs <T LHB (Layer A)
    "t1o_lhb_t0_hit", "t1o_lhb_t0_clean_inst", "t1o_lhb_t0_lhasa",
    "d3_lhb_clean_inst", "d3_lhasa_max_10d",
    # V34 Cross-Strategy Shared Zero-Fin + Whitelist Inst
    "d2_hr10_t", "d2_hr30_t", "d1_real_free_mcap", "d1_real_turn", "d1_turn_pct",
    "d1_pos180", "d1_clx_mine", "d8_xq_cs_5d", "d10_anti_crowd_acc_smallrfm",
    "d5_inst3_t1", "d6_us_scissor_20d", "d10_us_scissor_x_lowpos", "d7_kpl_elo_5d",
    "inst_fund_cnt", "inst_top50_pm_cnt",
]


def compute_fwd_open_to_close_net(df: pd.DataFrame, hub: dict[str, Any], h_days: int) -> np.ndarray:
    d2i, t2m, T = hub["d2i"], hub["t2m"], hub["T"]
    ao, ac = hub["ao"], hub["ac_ff"]
    out = np.full(len(df), np.nan, dtype=np.float64)
    for i, r in enumerate(df[["date", "ticker"]].itertuples(index=False)):
        ts = d2i.get(str(r[0]), -1)
        m = t2m.get(str(r[1]), -1)
        if ts < 0 or m < 0:
            continue
        ent_t = ts + 1
        ex_t = ts + h_days
        if ex_t >= T:
            continue
        p0 = float(ao[ent_t, m])
        p1 = float(ac[ex_t, m])
        if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
            out[i] = p1 / p0 - 1.0 - 0.0030
    return out


def safe_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 15 or np.std(x[m]) < 1e-12 or np.std(y[m]) < 1e-12:
        return 0.0, 1.0, int(m.sum())
    res = spearmanr(x[m], y[m])
    ic = float(res.statistic) if np.isfinite(res.statistic) else 0.0
    pv = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0
    return ic, pv, int(m.sum())


def q5_spread_bp(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[m], y[m]
    if len(xv) < 25 or np.std(xv) < 1e-12:
        return 0.0
    uniq = np.unique(xv)
    if len(uniq) == 2:
        return float((np.mean(yv[xv == uniq[1]]) - np.mean(yv[xv == uniq[0]])) * 10000.0)
    q20, q80 = np.nanpercentile(xv, [20, 80])
    hi = yv[xv >= q80]
    lo = yv[xv <= q20]
    if len(hi) < 3 or len(lo) < 3:
        return 0.0
    return float((np.mean(hi) - np.mean(lo)) * 10000.0)


def main() -> None:
    cat = pd.read_csv(WAVE2B_DIR / "factor_catalog_wave2b.csv")
    hub, _, _ = eng.load_ro_hub_and_ref()

    is_pools: dict[str, pd.DataFrame] = {}
    for fam in ("S1", "S2", "S3", "S4"):
        df = pd.read_parquet(CACHE_DIR / f"pool_{fam.lower()}_isval.parquet")
        df_is = df[(df["date"].astype(str) >= eng.IS_LO) & (df["date"].astype(str) <= eng.IS_HI)].copy().reset_index(drop=True)
        sc_col = eng.NATIVE_SC_COL[fam]
        keep = df_is[sc_col].to_numpy(np.float64) >= BOUNDARY_LO[fam]
        if fam == "S4" and "orig_pass_gate" in df_is.columns:
            keep &= df_is["orig_pass_gate"].to_numpy(bool)
        df_is = df_is.loc[keep].copy().reset_index(drop=True)
        df_is["fwd_h_net"] = compute_fwd_open_to_close_net(df_is, hub, HOLD_DAYS[fam])
        df_is["yr"] = df_is["date"].astype(str).str[:4]
        is_pools[fam] = df_is
        print(f"  IS Boundary Pool [{fam}] n={len(df_is)}, native>={int(eng.NATIVE_THR[fam])}: n={(df_is[sc_col]>=eng.NATIVE_THR[fam]).sum()}")

    # 1. Full 400+ factor atlas on IS
    atlas_rows = []
    for r in cat.itertuples(index=False):
        fn = str(r.factor)
        row = {
            "factor": fn,
            "dimension": str(r.dimension),
            "source": str(r.source),
            "pit_layer": str(r.pit_layer),
            "t1o_only": int(r.t1o_only),
            "description": str(r.description),
        }
        ics = []
        for fam in ("S1", "S2", "S3", "S4"):
            df_f = is_pools[fam]
            if fn not in df_f.columns or not pd.api.types.is_numeric_dtype(df_f[fn]):
                row[f"{fam}_ic"] = 0.0
                row[f"{fam}_q5bp"] = 0.0
                row[f"{fam}_yr_cons"] = 0
                continue
            xv = df_f[fn].to_numpy(np.float64)
            yv = df_f["fwd_h_net"].to_numpy(np.float64)
            ic, _, _ = safe_spearman(xv, yv)
            q5 = q5_spread_bp(xv, yv)
            row[f"{fam}_ic"] = round(ic, 4)
            row[f"{fam}_q5bp"] = round(q5, 1)
            ics.append(abs(ic))
            # 3-year sign consistency
            yr_ics = []
            for y in ("2021", "2022", "2023"):
                my = df_f["yr"].to_numpy() == y
                yic, _, yn = safe_spearman(xv[my], yv[my])
                if yn >= 8 and abs(yic) > 0.01:
                    yr_ics.append(1 if yic > 0 else -1)
            same = sum(1 for s in yr_ics if (s > 0) == (ic >= 0)) if ic != 0 else 0
            row[f"{fam}_yr_cons"] = int(same)
        row["mean_abs_ic"] = round(float(np.mean(ics)) if ics else 0.0, 4)
        atlas_rows.append(row)

    atlas_df = pd.DataFrame(atlas_rows)
    atlas_df.to_csv(WAVE2B_DIR / "factor_atlas_200plus.csv", index=False)
    print(f"Saved factor_atlas_200plus.csv ({len(atlas_df)} unique factors)")

    # 2. Focused Thermometer & Cross-Strategy Anatomy Report
    anat = {}
    for fam in ("S1", "S2", "S3", "S4"):
        df_f = is_pools[fam]
        yv = df_f["fwd_h_net"].to_numpy(np.float64)
        thr_m = df_f[eng.NATIVE_SC_COL[fam]].to_numpy(np.float64) >= eng.NATIVE_THR[fam]
        rows_f = []
        for fn in FOCUS_THERM_FACTORS:
            if fn not in df_f.columns:
                continue
            xv = df_f[fn].to_numpy(np.float64)
            ic_b, p_b, n_b = safe_spearman(xv, yv)
            ic_t, p_t, n_t = safe_spearman(xv[thr_m], yv[thr_m])
            q5_b = q5_spread_bp(xv, yv)
            q5_t = q5_spread_bp(xv[thr_m], yv[thr_m])
            nz_pct = float(np.mean(np.nan_to_num(xv, nan=0.0) != 0.0) * 100.0)
            yr_s = []
            for y in ("2021", "2022", "2023"):
                my = df_f["yr"].to_numpy() == y
                yi, _, yn = safe_spearman(xv[my], yv[my])
                yr_s.append(round(yi, 3) if yn >= 8 else None)
            rows_f.append({
                "factor": fn,
                "pit_layer": "B_T1730_T1O" if (fn.startswith("t1o_") or fn.startswith("d3_margin_")) else "A_LE_1500",
                "ic_bound": round(ic_b, 4), "q5bp_bound": round(q5_b, 1),
                "ic_thr": round(ic_t, 4), "q5bp_thr": round(q5_t, 1),
                "nz_pct": round(nz_pct, 1), "yr_ics": yr_s,
            })
        rows_f.sort(key=lambda z: -abs(z["ic_bound"]))
        anat[fam] = rows_f
        print(f"\n=== IS ANATOMY TOP 15 [{fam} {eng.STRAT_NAMES_CN[fam]}] (Boundary n={len(df_f)}, >=thr n={int(thr_m.sum())}) ===")
        for item in rows_f[:15]:
            print(f"  {item['factor']:<28s} [{item['pit_layer'][:1]}] IC_bnd={item['ic_bound']:+.3f}({item['q5bp_bound']:+.0f}bp) | IC_thr={item['ic_thr']:+.3f} | yrs={item['yr_ics']}")

        # Regime-split anatomy for seemingly weak or sign-flipping factors (20cm vs 10cm, low vs high pos180, small vs large rfm)
        is20 = df_f["d2_is_20cm"].to_numpy(np.float64) > 0.5 if "d2_is_20cm" in df_f.columns else np.zeros(len(df_f), dtype=bool)
        hipos = df_f["d1_pos180"].to_numpy(np.float64) >= 0.65 if "d1_pos180" in df_f.columns else np.zeros(len(df_f), dtype=bool)
        smrfm = df_f["d1_real_free_mcap"].to_numpy(np.float64) <= 35.0 if "d1_real_free_mcap" in df_f.columns else np.zeros(len(df_f), dtype=bool)
        reg_flips = []
        for fn in FOCUS_THERM_FACTORS:
            if fn not in df_f.columns:
                continue
            xv = df_f[fn].to_numpy(np.float64)
            for r_nm, ma, mb in [("20cm_vs_10cm", is20, ~is20), ("hiPos_vs_loPos", hipos, ~hipos), ("smRfm_vs_lgRfm", smrfm, ~smrfm)]:
                ica, _, na = safe_spearman(xv[ma], yv[ma])
                icb, _, nb = safe_spearman(xv[mb], yv[mb])
                if na >= 12 and nb >= 12 and abs(ica - icb) >= 0.22:
                    reg_flips.append({"factor": fn, "split": r_nm, "ic_A": round(ica, 3), "n_A": na, "ic_B": round(icb, 3), "n_B": nb, "gap": round(abs(ica - icb), 3)})
        reg_flips.sort(key=lambda z: -z["gap"])
        anat[f"{fam}_regime_splits"] = reg_flips[:20]
        if reg_flips:
            print(f"  [Regime Splits Top 6 {fam}]:")
            for rf in reg_flips[:6]:
                print(f"    {rf['factor']:<26s} {rf['split']:<15s} A={rf['ic_A']:+.3f}(n={rf['n_A']}) vs B={rf['ic_B']:+.3f}(n={rf['n_B']})")

    with open(WAVE2B_DIR / "is_thermometer_anatomy.json", "w") as f:
        json.dump(anat, f, indent=2, ensure_ascii=False)
    print(f"\n[Step 2 Done] Saved is_thermometer_anatomy.json | RSS={eng.rss_mb()} MB")


if __name__ == "__main__":
    main()
