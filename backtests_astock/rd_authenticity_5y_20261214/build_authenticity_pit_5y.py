#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Build 5-year strictly PIT authenticity_pit_5y.parquet + Gate 0 truncation & coverage audit."""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from auth_pit_common import OUT_DIR, SFC_PQ  # noqa: E402
from auth_pit_inst_ir import compute_family_c, compute_family_d  # noqa: E402
from auth_pit_revealed_industry import compute_revealed_and_orthodox  # noqa: E402
from auth_pit_tape_kpl import (  # noqa: E402
    compute_kpl_tape_and_family_b,
    compute_sw2_tape_features,
    load_panel_and_returns,
)


def build_table(cutoff: str) -> pd.DataFrame:
    t0 = time.time()
    ctx = load_panel_and_returns(cutoff)
    sfc = ctx["sfc"]
    print(f"[build] cutoff={cutoff} rows={len(sfc)} dates={len(ctx['sfc_dates'])} elapsed={time.time()-t0:.1f}s", flush=True)

    sw2_feats, sw2_int = compute_sw2_tape_features(ctx, cutoff)
    print(f"[build] Family A1 (SW2 tape) done elapsed={time.time()-t0:.1f}s", flush=True)

    kpl_b = compute_kpl_tape_and_family_b(ctx, sw2_int["sw2_id"], sw2_int["all_sw_lookup"], cutoff)
    prim_pid = kpl_b.pop("prim_pid_mat")
    plates = kpl_b.pop("plates")
    kpl_idx_mat = kpl_b.pop("kpl_idx_mat")
    kpl_c20_own = kpl_b.pop("kpl_c20_own")
    kpl_c60_own = kpl_b.pop("kpl_c60_own")
    kpl_c120_own = kpl_b.pop("kpl_c120_own")
    mainop_match_mat = kpl_b.pop("mainop_match_mat")
    mainop_rev_only_mat = kpl_b.pop("mainop_rev_only_mat")
    mainop_new_match_mat = kpl_b.pop("mainop_new_match_mat")
    sw2_purity_mat = kpl_b.pop("sw2_purity_mat")
    print(f"[build] Family A2 + B (KPL/MAINOP/ZSXQ) done elapsed={time.time()-t0:.1f}s", flush=True)

    rev_feats = compute_revealed_and_orthodox(
        ctx, sw2_int["sw2_id"], sw2_int["sw2_names"], sw2_int["sw2_idx"],
        sw2_int["sw2_c20_own"], sw2_int["sw2_c60_own"], prim_pid, plates,
        kpl_idx_mat, kpl_c20_own, kpl_c60_own, kpl_c120_own,
        mainop_match_mat, mainop_rev_only_mat, mainop_new_match_mat, sw2_purity_mat, cutoff,
    )
    del sw2_int, kpl_idx_mat, kpl_c20_own, kpl_c60_own, kpl_c120_own, mainop_match_mat, mainop_rev_only_mat, mainop_new_match_mat, sw2_purity_mat
    gc.collect()
    print(f"[build] Buwen 2-Layer Revealed Attribution done elapsed={time.time()-t0:.1f}s", flush=True)

    fam_c = compute_family_c(ctx, prim_pid, plates, cutoff)
    del prim_pid, plates
    gc.collect()
    print(f"[build] Family C (Broker/Fund/Survey) done elapsed={time.time()-t0:.1f}s", flush=True)

    fam_d = compute_family_d(ctx, cutoff)
    print(f"[build] Family D (Notices/IR QA) done elapsed={time.time()-t0:.1f}s", flush=True)

    # Assemble DataFrame
    out = pd.DataFrame({
        "date": sfc["date"].to_numpy(),
        "code6": sfc["code6"].to_numpy(),
    })
    for d in (sw2_feats, kpl_b, rev_feats, fam_c, fam_d):
        for k, v in d.items():
            out[k] = v

    # Unified Family A tape features (prefer KPL when present, fall back to SW2 for >=99% coverage)
    has_k60 = np.isfinite(out["kpl_ex_corr_60d"].to_numpy(np.float32))
    out["tape_corr_60d"] = np.where(has_k60, out["kpl_ex_corr_60d"], out["sw2_ex_corr_60d"]).astype(np.float32)
    out["tape_corr_120d"] = np.where(np.isfinite(out["kpl_ex_corr_120d"]), out["kpl_ex_corr_120d"], out["sw2_ex_corr_120d"]).astype(np.float32)
    out["tape_max_20d_corr"] = np.where(np.isfinite(out["kpl_max_20d_corr_120d"]), out["kpl_max_20d_corr_120d"], out["sw2_max_20d_corr_120d"]).astype(np.float32)
    out["tape_top15_ex_ret"] = np.where(np.isfinite(out["kpl_top15_ex_ret_120d"]), out["kpl_top15_ex_ret_120d"], out["sw2_top15_ex_ret_120d"]).astype(np.float32)
    out["tape_top15_zt_rate"] = np.where(np.isfinite(out["kpl_top15_zt_rate_120d"]), out["kpl_top15_zt_rate_120d"], out["sw2_top15_zt_rate_120d"]).astype(np.float32)

    # astock2 Proxy 1: Main-up sync score (0..100, strictly PIT continuous)
    zt_sc = np.clip(out["tape_top15_zt_rate"].fillna(0.0).to_numpy(np.float32) / 0.35, 0.0, 1.0) * 40.0
    ex_sc = np.clip(out["tape_top15_ex_ret"].fillna(0.0).to_numpy(np.float32) / 4.0, 0.0, 1.0) * 30.0
    cr_max = np.maximum(out["tape_corr_60d"].fillna(0.0).to_numpy(np.float32), out["tape_max_20d_corr"].fillna(0.0).to_numpy(np.float32))
    cr_sc = np.clip(cr_max / 0.65, 0.0, 1.0) * 30.0
    out["tape_main_up_sync_score"] = np.where(
        np.isfinite(out["tape_corr_60d"]),
        (zt_sc + ex_sc + cr_sc),
        np.nan,
    ).astype(np.float32)


    # astock2 Proxy 4: Hard falsification flag
    falsify = (
        ((out["ir_neg_coldwater_90d"] > 0) | (out["notice_abn_clarify_90d"] > 0))
        & (out["tape_corr_60d"].fillna(0.0) < 0.20)
        & (out["ir_pos_supply_180d"] == 0)
    )
    out["hard_falsify_flag"] = falsify.astype(np.int8)

    # Family E: Non-financial authenticity score (0..100) + tier (0..3) + Institutional control score
    t_sync = out["tape_main_up_sync_score"].fillna(0.0).to_numpy(np.float32)
    k_foc = out["kpl_theme_focus_180d"].to_numpy(np.float32)
    k_cnt = np.clip(out["kpl_theme_cnt_180d"].to_numpy(np.float32) / 5.0, 0.0, 1.0)
    k_hist_sc = (k_foc * 10.0 + k_cnt * 10.0) * (out["kpl_theme_cnt_180d"].to_numpy(np.float32) > 0)
    pos_verify_sc = (
        np.clip(out["mainop_match_kpl"].to_numpy(np.float32) * 15.0, 0.0, 10.0)
        + np.clip(out["ir_pos_supply_180d"].to_numpy(np.float32) * 2.5, 0.0, 10.0)
    )
    neg_pen = np.where(out["hard_falsify_flag"].to_numpy(np.int8) == 1, 25.0, 0.0) + np.clip(
        out["ir_neg_coldwater_90d"].to_numpy(np.float32) * 5.0, 0.0, 15.0
    )
    nonfin_raw = np.clip(t_sync * 0.65 + k_hist_sc + pos_verify_sc - neg_pen, 0.0, 100.0)
    out["auth_tape_nonfin_score"] = np.where(np.isfinite(out["tape_corr_60d"]), nonfin_raw, np.nan).astype(np.float32)

    tier_e = np.full(len(out), 1, dtype=np.int8)
    tier_e[(out["tape_main_up_sync_score"].fillna(0.0) >= 35.0)] = 2
    tier_e[(out["tape_main_up_sync_score"].fillna(0.0) >= 55.0) & (out["kpl_theme_cnt_180d"] >= 2) & (out["ir_neg_coldwater_90d"] == 0)] = 3
    tier_e[(out["hard_falsify_flag"] == 1) | ((out["tape_corr_60d"].fillna(0.0) < 0.10) & (out["kpl_is_first_label"] == 1))] = 0
    out["auth_nonfin_tier"] = tier_e

    inst_sc = (
        np.clip(out["fund_cnt_pit"].to_numpy(np.float32) / 30.0, 0.0, 1.0) * 40.0
        + np.clip(out["broker_rpt_cnt_180d"].to_numpy(np.float32) / 10.0, 0.0, 1.0) * 35.0
        + np.clip(out["inst_survey_org_180d"].to_numpy(np.float32) / 30.0, 0.0, 1.0) * 25.0
    )
    out["auth_inst_trad_score"] = inst_sc.astype(np.float32)
    return out


def run_gate0_audit(df_full: pd.DataFrame, df_trunc: pd.DataFrame) -> dict[str, Any]:
    sfc_meta = pd.read_parquet(SFC_PQ, columns=["date", "code6", "is_st", "listed_days"])
    sfc_meta["date"] = sfc_meta["date"].astype(str).str[:10]
    sfc_meta["code6"] = sfc_meta["code6"].astype(str).str.zfill(6)
    sfc_meta = sfc_meta.sort_values(["date", "code6"]).drop_duplicates(["date", "code6"])
    m = df_full.merge(sfc_meta, on=["date", "code6"], how="left")
    sub = m[(m["date"] >= "2021-02-01") & (m["listed_days"].fillna(0) > 20) & (~m["is_st"].fillna(False))]
    s21 = sub[sub["date"] < "2025-01-01"]
    s25 = sub[sub["date"] >= "2025-01-01"]

    conditional_cols = {
        "kpl_ex_corr_20d", "kpl_ex_corr_60d", "kpl_ex_corr_120d", "kpl_max_20d_corr_120d",
        "kpl_top15_ex_ret_120d", "kpl_top15_zt_rate_120d", "sw2_purity_in_theme", "mainop_top1_rev_pct",
        "rev_top1_kpl_corr_20d", "rev_top1_kpl_corr_60d", "target_kpl_corr_pct_20d",
        "target_kpl_corr_pct_60d", "target_kpl_corr_pct_120d",
    }
    era25_only_cols = {"zsxq_theme_hits_60d"}
    skip_cols = {"date", "code6", "kpl_primary_plate", "rev_top1_sw2_60d", "rev_top1_kpl_20d", "rev_top1_kpl_60d"}

    # Truncation drift check on <= 2024-12-31
    f_cut = df_full[df_full["date"] <= "2024-12-31"].sort_values(["date", "code6"]).reset_index(drop=True)
    t_cut = df_trunc.sort_values(["date", "code6"]).reset_index(drop=True)
    assert len(f_cut) == len(t_cut), f"Row mismatch: {len(f_cut)} vs {len(t_cut)}"

    col_stats: dict[str, Any] = {}
    issues: list[str] = []
    max_drift = 0.0

    for col in df_full.columns:
        if col in skip_cols:
            continue
        c21 = float(s21[col].notna().mean() * 100.0)
        c25 = float(s25[col].notna().mean() * 100.0)
        nz21 = float((s21[col].fillna(0) != 0).mean() * 100.0)
        nz25 = float((s25[col].fillna(0) != 0).mean() * 100.0)

        # Truncation drift
        a = f_cut[col].to_numpy()
        b = t_cut[col].to_numpy()
        na_a, na_b = pd.isna(a), pd.isna(b)
        na_diff = int(np.sum(na_a != na_b))
        both_ok = (~na_a) & (~na_b)
        drift = float(np.max(np.abs(a[both_ok].astype(np.float64) - b[both_ok].astype(np.float64)))) if both_ok.any() else 0.0
        if na_diff > 0:
            drift = max(drift, 999.0)
        max_drift = max(max_drift, drift)
        if drift > 1e-6:
            issues.append(f"{col} truncation drift {drift:.6g} > 1e-6 (na_diff={na_diff})")

        if col in era25_only_cols:
            if c21 > 0.01:
                issues.append(f"{col} leaked into 21-24 ({c21:.2f}%)")
            if c25 == 0.0:
                issues.append(f"{col} empty in 25-26")
        elif col in conditional_cols:
            if c21 == 0.0 or c25 == 0.0:
                issues.append(f"{col} era cliff (21-24={c21:.1f}%, 25-26={c25:.1f}%)")
        else:
            if c21 < 95.0 or c25 < 95.0:
                issues.append(f"{col} coverage < 95% (21-24={c21:.1f}%, 25-26={c25:.1f}%)")

        v21 = s21[col].dropna().astype(float)
        v25 = s25[col].dropna().astype(float)
        col_stats[col] = {
            "cov_21_24%": round(c21, 2), "cov_25_26%": round(c25, 2),
            "nonzero_21_24%": round(nz21, 2), "nonzero_25_26%": round(nz25, 2),
            "mean_21_24": round(float(v21.mean()), 4) if len(v21) else None,
            "mean_25_26": round(float(v25.mean()), 4) if len(v25) else None,
            "p50_21_24": round(float(v21.median()), 4) if len(v21) else None,
            "p50_25_26": round(float(v25.median()), 4) if len(v25) else None,
            "trunc_drift": round(drift, 8),
        }

    asof = str(df_full["date"].max())
    sfc_asof = str(sfc_meta["date"].max())
    if asof != sfc_asof:
        issues.append(f"asof mismatch: {asof} vs {sfc_asof}")

    return {
        "gate": "Gate0_PIT",
        "pass": len(issues) == 0,
        "rows_total": int(len(df_full)),
        "dates_total": int(df_full["date"].nunique()),
        "codes_total": int(df_full["code6"].nunique()),
        "dup_pk_count": int(df_full.duplicated(["date", "code6"]).sum()),
        "data_as_of_date": asof,
        "sfc_as_of_date": sfc_asof,
        "truncation_cutoff": "2024-12-31",
        "max_truncation_drift": round(max_drift, 8),
        "yfinance_imported": "yfinance" in sys.modules,
        "issues": issues,
        "source_audit_notes": [
            "KPL: kpl_plates_2018_2026_merged.jsonl covers 1440/1440 SFC dates (kpl_plates_5y_2021_2026_complete.jsonl stopped at 2026-11-10).",
            "Notices: cninfo_notices_5y_pit.db lacks full_text and has a 2022-2024 non-earnings gap; merged with pit_reg_tox_notices_5y_complete.parquet for continuous 2021-2026 abnormality/clarification/toxic coverage.",
            "IR QA: cninfo_ir_qa_5y_pit.db covers all years 2021-2026 continuously (4,187-7,992/yr) with full_text.",
            "ZSXQ: zsxq_pit_theme_events.parquet strictly masked NaN before 2025-02-14 (never zero-filled).",
        ],
        "columns": col_stats,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-12-11")
    ap.add_argument("--skip-trunc-audit", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_full = build_table(args.cutoff)
    out_pq = OUT_DIR / "authenticity_pit_5y.parquet"
    df_full.to_parquet(out_pq, index=False)
    print(f"[build] saved {out_pq} ({out_pq.stat().st_size / 1e6:.1f} MB)", flush=True)

    if not args.skip_trunc_audit:
        print("[audit] running 2024-12-31 physical truncation build...", flush=True)
        df_trunc = build_table("2024-12-31")
        report = run_gate0_audit(df_full, df_trunc)
        rep_p = OUT_DIR / "gate0_pit_report.json"
        rep_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[audit] gate0 pass={report['pass']} max_drift={report['max_truncation_drift']} issues={report['issues']}", flush=True)


if __name__ == "__main__":
    main()
