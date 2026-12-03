#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_is_anatomy_runner.py — Strictly IS (2021-01-04..2023-12-31) Factor Atlas & Anatomy on Intact V3.3 Pools.
Generates factor_atlas_200plus.csv and is_anatomy.json in track_{s1,s2,s3,s4}/ (plus S3_Theme_SecIn20 sub-analysis).
Zero VAL/VAULT touch! Zero financials!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

V2_DIR = Path(__file__).resolve().parent
if str(V2_DIR) not in sys.path:
    sys.path.insert(0, str(V2_DIR))

import v2_intact_bridge as v2  # noqa: E402
import v3_coev_factor_bridge as br  # noqa: E402


TRACK_CONFIGS = {
    "S1": {"dir": "track_s1", "thr": 125.0, "near_thr": 110.0, "H": 40, "tie": "s1_tie_orig"},
    "S2": {"dir": "track_s2", "thr": 91.0,  "near_thr": 81.0,  "H": 10, "tie": "s2_tie_orig"},
    "S3": {"dir": "track_s3", "thr": 118.0, "near_thr": 106.0, "H": 10, "tie": "s3_tie_orig"},
    "S4": {"dir": "track_s4", "thr": 118.0, "near_thr": 106.0, "H": 20, "tie": "j"},
}


def add_v2_2nd_order_factors(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Build clean V2 2nd-order interactions leveraging fund_cnt/top50_pm + cross-strategy factors."""
    out = df.copy()
    specs = []

    fc = np.nan_to_num(out["f_fund_cnt"].to_numpy(np.float64), nan=0.0)
    pm_nf = np.nan_to_num(out["f_pm_newface_anti_old"].to_numpy(np.float64), nan=0.0)
    pm_p4 = np.nan_to_num(out["f_pm_prev4q_max"].to_numpy(np.float64), nan=0.0)
    fsq = np.nan_to_num(out["f_fh_sweet_qoq"].to_numpy(np.float64), nan=0.0)
    rt20 = np.clip(np.nan_to_num(out["d1_real_turn_20d"].to_numpy(np.float64), nan=5.0), 0.1, 60.0)
    rt5 = np.clip(np.nan_to_num(out["d1_real_turn_5d"].to_numpy(np.float64), nan=5.0), 0.1, 60.0)
    hr10m = np.clip(np.nan_to_num(out["d2_hr10_min10"].to_numpy(np.float64), nan=0.4), 0.0, 1.5)
    hr30b = np.clip(np.nan_to_num(out["d2_hr30_bench_pit"].to_numpy(np.float64), nan=0.8), 0.0, 2.5)
    swk = np.clip(np.nan_to_num(out["d10_coev_s2_stealth_wake"].to_numpy(np.float64), nan=0.0), 0.0, 10.0)
    lhs = np.clip(np.nan_to_num(out["d4_lhb_lhasa_max_10d"].to_numpy(np.float64), nan=0.0), 0.0, 1.0)
    inst_lh = np.clip(np.nan_to_num(out["d4_lhb_inst_minus_lhasa"].to_numpy(np.float64), nan=0.0), -2.0, 5.0)
    kpl_cnt = np.clip(np.nan_to_num(out["d6_kpl_in20d_cnt"].to_numpy(np.float64), nan=0.0), 0.0, 20.0)
    eff = np.clip(np.nan_to_num(out["d3_ret_per_turn_x_clv"].to_numpy(np.float64), nan=0.0), -5.0, 20.0)
    rfm = np.clip(np.nan_to_num(out["d1_real_fmv_yi"].to_numpy(np.float64), nan=30.0), 1.0, 3000.0)
    i3 = np.clip(np.nan_to_num(out["d5_k_inst3_t1"].to_numpy(np.float64), nan=0.0), -2.0, 3.0)
    sh5 = np.clip(np.nan_to_num(out["d8_k2_sh_5d"].to_numpy(np.float64), nan=0.0), -0.5, 0.5)
    d20rk = np.nan_to_num(out["d5_sw2_d20_rk"].to_numpy(np.float64), nan=0.5)

    # 1. Fund sweet zone (2..80) * Stealth wake * No-Lhasa
    f_sw = ((fc >= 2.0) & (fc <= 80.0)).astype(np.float64)
    out["v2_inst_sweet_x_stealth"] = (f_sw * swk * (1.0 - lhs)).astype(np.float32)
    specs.append({"factor": "v2_inst_sweet_x_stealth", "dim": "D10_V2_2nd", "source_strategy": "V3.3公募×缩量二波", "desc": "公募甜区(2-80)*暗马唤醒*去拉萨"})

    # 2. PM new-face & low old-crowd * Stealth / Lock
    out["v2_pm_nf_x_hr10_dry"] = ((pm_nf + fsq) * hr10m / (1.0 + rt5 / 10.0)).astype(np.float32)
    specs.append({"factor": "v2_pm_nf_x_hr10_dry", "dim": "D10_V2_2nd", "source_strategy": "V3.3新面孔×缩量二波", "desc": "基金新面孔/甜区净增*10日异动空间*低换手锁仓"})

    # 3. Anti-indicator: Old-crowd * High Real Turnover * Lhasa poison
    old_c = np.maximum(0.0, np.minimum(1.0, (fc - 100.0) / 100.0)) + 0.5 * (pm_p4 >= 3.0).astype(np.float64)
    out["v2_anti_oldcrowd_x_highturn"] = (old_c * (rt20 / 10.0) * (1.0 + 2.0 * lhs)).astype(np.float32)
    specs.append({"factor": "v2_anti_oldcrowd_x_highturn", "dim": "D10_V2_Anti", "source_strategy": "V3.3老抱团×真实换手×拉萨", "desc": "反指:老抱团拥挤×高真实换手×拉萨出货"})

    # 4. Anti-indicator: KPL over-heated * high sector rank * high turnover (S2/S3 trap)
    out["v2_anti_kpl_crowd_turn"] = (np.log1p(kpl_cnt) * np.maximum(0.0, d20rk - 0.5) * (rt5 / 10.0)).astype(np.float32)
    specs.append({"factor": "v2_anti_kpl_crowd_turn", "dim": "D10_V2_Anti", "source_strategy": "KPL热榜×申万拥挤×换手", "desc": "反指:KPL热股高频拥挤×高位板块×高换手"})

    # 5. Clean efficiency * Benchmark room * Real FMV (>=40亿 anchor)
    out["v2_clean_eff_x_room_mv"] = (eff * np.minimum(hr30b, 1.5) * np.minimum(1.2, np.sqrt(rfm / 40.0))).astype(np.float32)
    specs.append({"factor": "v2_clean_eff_x_room_mv", "dim": "D10_V2_2nd", "source_strategy": "20cm补涨×缩量二波", "desc": "单位换手效率CLV×相对指数异动空间×流通盘韧性"})

    # 6. Inst3 lead * (1 + clean LHB) / (1 + sh5 retail surge)
    out["v2_inst_lead_vs_retail"] = (i3 * (1.0 + 0.3 * inst_lh) / (1.0 + np.maximum(0.0, sh5 * 20.0))).astype(np.float32)
    specs.append({"factor": "v2_inst_lead_vs_retail", "dim": "D10_V2_2nd", "source_strategy": "V3.3三层×20cm龙虎榜", "desc": "机构三层先导×干净龙虎榜/(1+散户抢筹度)"})

    # 1b. Fund qcore sweet zone (2..80, Q1/Q3 core-only) * Stealth wake * No-Lhasa
    fqc = np.nan_to_num(out["f_fh_qcore_cnt"].to_numpy(np.float64), nan=0.0) if "f_fh_qcore_cnt" in out.columns else fc
    f_qc_sw = ((fqc >= 2.0) & (fqc <= 80.0)).astype(np.float64)
    out["v2_qcore_sweet_x_stealth"] = (f_qc_sw * swk * (1.0 - lhs)).astype(np.float32)
    specs.append({"factor": "v2_qcore_sweet_x_stealth", "dim": "D10_V2_2nd", "source_strategy": "V3.3核心×缩量二波", "desc": "公募核心甜区(Q1/Q3不续尾)*暗马唤醒*去拉萨"})

    v2.assert_v2_compliant(out, "add_v2_2nd_order_factors")
    return out, specs


def inspect_near_threshold_is(df: pd.DataFrame, score_col: str, thr: float, near_thr: float, specs_all: list[dict[str, str]], extra_m: np.ndarray | None = None) -> dict:
    """Strictly IS (2021-2023): compare selected winners vs losers AND near-miss winners vs losers."""
    m_base = (df["date"] >= v2.IS_START) & (df["date"] <= v2.IS_END) & (df["macro_gate"] == 1) & df["fwd_buyable"] & np.isfinite(df["fwd_ret"])
    if extra_m is not None:
        m_base &= extra_m
    sub_near = df[m_base & (df[score_col] >= near_thr)].copy()
    sub_sel = df[m_base & (df[score_col] >= thr)].copy()

    def _top_ic(sdf: pd.DataFrame, min_n: int = 30) -> tuple[list[dict], list[dict]]:
        if len(sdf) < min_n:
            return [], []
        ret = sdf["fwd_ret"].to_numpy(np.float64)
        rows = []
        seen = set()
        for item in specs_all:
            fn = item["factor"]
            if fn in seen or fn not in sdf.columns:
                continue
            seen.add(fn)
            x = pd.to_numeric(sdf[fn], errors="coerce").to_numpy(np.float64)
            ok = np.isfinite(x)
            if ok.sum() < min_n or np.std(x[ok]) < 1e-12:
                continue
            rho, pv = spearmanr(x[ok], ret[ok])
            if not np.isfinite(rho):
                continue
            q20, q80 = np.quantile(x[ok], [0.2, 0.8])
            spr = float((np.mean(ret[ok & (x >= q80)]) - np.mean(ret[ok & (x <= q20)])) * 100.0) if (q80 > q20 and (ok & (x >= q80)).sum() >= 5 and (ok & (x <= q20)).sum() >= 5) else 0.0
            rows.append({"factor": fn, "src": item["source_strategy"], "n": int(ok.sum()), "ic": round(float(rho), 4), "p": round(float(pv), 5), "spread_pct": round(spr, 2)})
        rows.sort(key=lambda r: r["ic"], reverse=True)
        return rows[:25], sorted(rows, key=lambda r: r["ic"])[:20]

    near_pos, near_neg = _top_ic(sub_near, min_n=30)
    sel_pos, sel_neg = _top_ic(sub_sel, min_n=25)
    return {
        "n_near": int(len(sub_near)),
        "near_mean_ret_pct": round(float(sub_near["fwd_ret"].mean() * 100.0), 2) if len(sub_near) else None,
        "near_wr_pct": round(float((sub_near["fwd_ret"] > 0).mean() * 100.0), 1) if len(sub_near) else None,
        "n_sel": int(len(sub_sel)),
        "sel_mean_ret_pct": round(float(sub_sel["fwd_ret"].mean() * 100.0), 2) if len(sub_sel) else None,
        "sel_wr_pct": round(float((sub_sel["fwd_ret"] > 0).mean() * 100.0), 1) if len(sub_sel) else None,
        "near_top_pos": near_pos,
        "near_top_neg": near_neg,
        "sel_top_pos": sel_pos,
        "sel_top_neg": sel_neg,
    }


def main() -> None:
    target = sys.argv[1] if len(sys.argv) > 1 else "ALL"
    strats = list(TRACK_CONFIGS.keys()) if target == "ALL" else [target]
    for sc in strats:
        cfg = TRACK_CONFIGS[sc]
        df_raw, _ = v2.load_v2_track(sc, end_cutoff="2026-12-02")
        df, extra_specs = add_v2_2nd_order_factors(df_raw)
        out_dir = V2_DIR / cfg["dir"]
        out_dir.mkdir(parents=True, exist_ok=True)
        atlas_csv = out_dir / "factor_atlas_200plus.csv"
        adf, meta = v2.compute_v2_is_atlas_and_slices(df, extra_specs, atlas_csv, colinear_r=0.65, require_macro_gate=True)
        specs_all = v2.get_v2_factor_catalog(extra_specs)
        ex_m = (df["s4_strict_gate"] == 1).to_numpy(bool) if sc == "S4" else None
        sc_main = "score_v33_qcore" if sc == "S2" else "score_v33_orig"
        near_diag = inspect_near_threshold_is(df, sc_main, cfg["thr"], cfg["near_thr"], specs_all, extra_m=ex_m)

        top_pos = adf[adf["is_anti_poison"] == 0].head(30)[["factor", "source_strategy", "ic_is", "spread_pct", "ic_2021", "ic_2022", "ic_2023", "yr_consistent", "decollinear_kept", "desc"]].to_dict("records")
        top_anti = adf.sort_values("ic_is", ascending=True).head(25)[["factor", "source_strategy", "ic_is", "spread_pct", "ic_2021", "ic_2022", "ic_2023", "yr_consistent", "is_anti_poison", "desc"]].to_dict("records")

        anat = {
            "strategy": sc,
            "is_window": f"{v2.IS_START}..{v2.IS_END}",
            "meta": meta,
            "top_positive_pool": top_pos,
            "top_anti_pool": top_anti,
            "near_and_selected_is": near_diag,
        }
        if sc == "S3":
            anat["near_and_selected_is_theme_secin20"] = inspect_near_threshold_is(df, "score_theme_secin20", cfg["thr"], cfg["near_thr"], specs_all)
        elif sc == "S2":
            anat["near_and_selected_is_perstock"] = inspect_near_threshold_is(df, "score_v33_orig", cfg["thr"], cfg["near_thr"], specs_all)

        (out_dir / "is_anatomy.json").write_text(json.dumps(anat, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[IS ANATOMY {sc}] n_is={meta['n_is']} n_factors={meta['n_factors']} decol_kept={meta['n_decollinear_kept']} | near={near_diag['n_near']} sel={near_diag['n_sel']} | top3={[r['factor'] for r in top_pos[:3]]} | anti3={[r['factor'] for r in top_anti[:3]]} | rss={br.rss_mb()}MB")


if __name__ == "__main__":
    main()
