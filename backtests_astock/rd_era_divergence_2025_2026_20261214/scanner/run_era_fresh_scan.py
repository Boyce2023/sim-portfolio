#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_era_fresh_scan.py — Full-market 6-dim x 7-tier x 5-epoch era reversal & activation scanner."""
from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd

from _build_transition_panel import build_panel
from _factor_specs import get_all_buckets
from _scanner_common import EPOCHS, OUT_DIR, eval_bucket_epoch

ARCHETYPES: list[tuple[str, Any, int]] = [
    ("10cm_1to2", lambda d: d["grp"] == "10cm_1to2", 15),
    ("10cm_首阴反包", lambda d: (d["grp"] == "10cm_1to2") & d["d0_prev_zt"], 10),
    ("10cm_2to3", lambda d: d["grp"] == "10cm_2to3", 12),
    ("10cm_3to4", lambda d: d["grp"] == "10cm_3to4", 6),
    ("10cm_4to5+", lambda d: d["grp"] == "10cm_4to5+", 5),
    ("20cm_1to2", lambda d: d["grp"] == "20cm_1to2", 12),
    ("20cm_2plus", lambda d: d["grp"] == "20cm_2plus", 6),
]

ALL_EPOCHS = EPOCHS + [("P25_26", "2025-01-01", "2026-12-10")]


def _ep_masks(df: pd.DataFrame) -> dict[str, np.ndarray]:
    bd = df["buy_date"].to_numpy()
    return {nm: (bd >= lo) & (bd <= hi) for nm, lo, hi in ALL_EPOCHS}


def _classify_shift(r: dict[str, Any], min_days: int) -> tuple[str, float]:
    n1, d1 = r.get("P1_21_24Q3_n", 0) or 0, r.get("P1_21_24Q3_days", 0) or 0
    if n1 < min_days or d1 < min_days:
        return "LOW_N_P1", 0.0
    sp1 = r.get("P1_21_24Q3_sp_pp", np.nan)
    sp2 = r.get("P2_2025_sp_pp", np.nan)
    sp3 = r.get("P3_2026OOS_sp_pp", np.nan)
    if not (np.isfinite(sp1) and np.isfinite(sp2) and np.isfinite(sp3)):
        return "SKIP", 0.0
    if not ((sp2 >= 0.30 and sp3 >= 0.30) or (sp2 <= -0.30 and sp3 <= -0.30)):
        return "NO_CONSIST_25_26", 0.0
    sign = 1.0 if sp2 > 0 else -1.0
    i2, i3 = r.get("P2_2025_indep_sp", np.nan), r.get("P3_2026OOS_indep_sp", np.nan)
    x2, x3 = r.get("P2_2025_ex5_sp", np.nan), r.get("P3_2026OOS_ex5_sp", np.nan)
    if not (np.isfinite(i2) and np.isfinite(i3) and np.isfinite(x2) and np.isfinite(x3)):
        return "FAIL_STRIP_NA", 0.0
    if min(i2 * sign, i3 * sign, x2 * sign, x3 * sign) <= 0.0:
        return "FAIL_STRIP", 0.0

    d2, d3 = (sp2 - sp1) * sign, (sp3 - sp1) * sign
    if min(d2, d3) < 0.45:
        return "NO_UPWARD_SHIFT", 0.0
    min_d = min(d2, d3)
    tp2, tp3 = abs(r.get("P2_2025_t_paired", 0.0) or 0.0), abs(r.get("P3_2026OOS_t_paired", 0.0) or 0.0)
    tu2, tu3 = abs(r.get("P2_2025_t_val", 0.0) or 0.0), abs(r.get("P3_2026OOS_t_val", 0.0) or 0.0)
    t_min = min(max(tp2, tu2), max(tp3, tu3))
    t_comb = max(abs(r.get("P25_26_t_val", 0.0) or 0.0), abs(r.get("P25_26_t_paired", 0.0) or 0.0))
    if t_min < 0.60 or t_comb < 1.30:
        return "LOW_T", 0.0

    if sp1 * sign <= -0.20 and min_d >= 0.70:
        cls, mult = "FULL_REVERSAL", 1.45
    elif abs(sp1) < 0.35 and min(abs(sp2), abs(sp3)) >= 0.35:
        cls, mult = "NEWLY_ACTIVE", 1.25
    elif min_d >= 1.00 and abs(r.get("P25_26_sp_pp", 0.0)) >= 1.6 * max(abs(sp1), 0.25):
        cls, mult = "REGIME_AMP", 1.0
    else:
        return "STABLE_OR_WEAK", 0.0

    sp1b = r.get("P1b_24Q4_sp_pp", 0.0)
    sp4 = r.get("P4_26H2_sp_pp", 0.0)
    bonus = 1.0 + (0.12 if (np.isfinite(sp1b) and sp1b * sign > 0.2) else 0.0) + (0.12 if (np.isfinite(sp4) and sp4 * sign > 0.2) else 0.0)
    score = round(mult * bonus * (min(min_d, 5.0) ** 0.7) * (min(t_comb, 4.5) ** 0.8), 3)
    return cls, score


def _run_5m_diagnostic(df: pd.DataFrame) -> list[dict[str, Any]]:
    sub5 = df[df["has_5m"] == True].copy()
    if sub5.empty:
        return []
    out = []
    ms = _ep_masks(sub5)
    specs = [
        ("sig_5m_first30_share", "F30_High(>45%)", sub5["sig_5m_first30_share"] > 0.45),
        ("sig_5m_first30_share", "F30_Low(<20%)", sub5["sig_5m_first30_share"] < 0.20),
        ("sig_5m_last30_share", "L30_High(>25%)", sub5["sig_5m_last30_share"] > 0.25),
    ]
    base_d = {nm: sub5.loc[m].groupby("buy_date")["net_ret_080"].mean() * 100.0 for nm, m in ms.items()}
    base_m = {nm: float(bd.mean()) if len(bd) else np.nan for nm, bd in base_d.items()}
    for col, bnm, cond in specs:
        row: dict[str, Any] = {"factor": col, "bucket": bnm}
        c_arr = cond.fillna(False).to_numpy(bool)
        for nm, m in ms.items():
            st = eval_bucket_epoch(sub5.loc[m & c_arr], base_m[nm], base_d[nm])
            row[f"{nm}_n"] = st["n"]
            row[f"{nm}_sp_pp"] = st["sp_pp"]
            row[f"{nm}_t"] = st["t_paired"]
        out.append(row)
    return out


def main() -> None:
    t0 = time.time()
    df = build_panel(force=False)
    buckets = get_all_buckets(df)
    print(f"[scan] panel={len(df):,} rows, {len(buckets)} buckets across 6 dims", flush=True)

    rows: list[dict[str, Any]] = []
    base_summary: dict[str, Any] = {}
    for gname, gfn, min_days in ARCHETYPES:
        gdf = df[gfn(df).fillna(False).to_numpy(bool)].copy().reset_index(drop=True)
        ems = _ep_masks(gdf)
        base_daily = {nm: gdf.loc[m].groupby("buy_date")["net_ret_080"].mean() * 100.0 for nm, m in ems.items()}
        base_dew = {nm: float(s.mean()) if len(s) else np.nan for nm, s in base_daily.items()}
        base_summary[gname] = {
            nm: {"n": int(m.sum()), "days": int(len(base_daily[nm])), "dew_avg": round(base_dew[nm], 3)}
            for nm, m in ems.items()
        }
        # Precompute bucket boolean masks on gdf
        for dim, col, bname, bfn in buckets:
            cmask = bfn(gdf).fillna(False).to_numpy(bool)
            rec: dict[str, Any] = {"grp": gname, "dim": dim, "factor": col, "bucket": bname, "min_days_req": min_days}
            ok_days = True
            for nm, m in ems.items():
                st = eval_bucket_epoch(gdf.loc[m & cmask], base_dew[nm], base_daily[nm])
                for k, v in st.items():
                    rec[f"{nm}_{k}"] = v
                if nm in ("P2_2025", "P3_2026OOS") and (st["days"] < min_days or st["n"] < min_days):
                    ok_days = False
            if ok_days:
                cls, sc = _classify_shift(rec, min_days)
            else:
                cls, sc = "LOW_N", 0.0
            rec["shift_class"] = cls
            rec["era_shift_score"] = sc
            rec["dir_25_26"] = "POS" if (rec.get("P2_2025_sp_pp", 0) or 0) > 0 else "NEG"
            rows.append(rec)

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "era_all_cells.csv", index=False)

    valid = res_df[res_df["shift_class"].isin(["FULL_REVERSAL", "NEWLY_ACTIVE", "REGIME_AMP"])].copy()
    is_mid_q = valid["bucket"].str.match(r"^Q[234]\(")
    is_vol_x = valid["factor"] == "auth_x_vol"
    has_p1_n = valid["P1_21_24Q3_n"].fillna(0) >= 15
    actionable = valid[(~is_mid_q) & (~is_vol_x) & has_p1_n].sort_values(["era_shift_score", "P25_26_sp_pp"], ascending=[False, False])
    dedup = actionable.drop_duplicates(subset=["grp", "factor"], keep="first").reset_index(drop=True)
    dedup["global_rank"] = range(1, len(dedup) + 1)

    # Balanced Top 25: take top 3 per board tier (up to 21), then fill to 25 by global_rank
    chosen_idx: list[int] = []
    for gname, _, _ in ARCHETYPES:
        sub_idx = dedup[dedup["grp"] == gname].head(3).index.tolist()
        chosen_idx.extend(sub_idx)
    for idx in dedup.index:
        if len(chosen_idx) >= 25:
            break
        if idx not in chosen_idx:
            chosen_idx.append(idx)
    top25 = dedup.loc[chosen_idx].sort_values("global_rank").copy().reset_index(drop=True)
    top25.insert(0, "rank", range(1, len(top25) + 1))
    top25["suggested_action"] = np.where(top25["dir_25_26"] == "POS", "BONUS_PREFER", "VETO_PENALTY")
    top25.to_csv(OUT_DIR / "era_fresh_top25.csv", index=False)

    # Also build dimension-level summary, Vol13T regime diagnostic & 5m diag
    dim_counts = actionable.groupby(["dim", "shift_class"]).size().unstack(fill_value=0).to_dict()
    diag_5m = _run_5m_diagnostic(df)
    vol_diag = []
    for gname, gfn, _ in ARCHETYPES:
        gdf = df[gfn(df).fillna(False).to_numpy(bool)]
        for v_lbl, vm in [("Vol_Lt13T", gdf["mkt_amt_t1_yi"] < 13000), ("Vol_Ge13T", gdf["mkt_amt_t1_yi"] >= 13000)]:
            sub_v = gdf[vm]
            bd_v = sub_v.groupby("buy_date")["net_ret_080"].mean() * 100.0
            bm_v = float(bd_v.mean()) if len(bd_v) else np.nan
            for fnm, cond in [
                ("auth_hi>=50", sub_v["auth_tape_nonfin_score"] >= 50),
                ("auth_lo<35", sub_v["auth_tape_nonfin_score"] < 35),
                ("kpl20_top5", sub_v["target_kpl_corr_rank_20d"] <= 5),
                ("kpl20_tail>15", sub_v["target_kpl_corr_rank_20d"] > 15),
                ("mainop_1", sub_v["mainop_match_kpl"] == 1),
                ("ir_coldwater_1", sub_v["ir_neg_coldwater_90d"] == 1),
                ("cap_ge50", sub_v["real_free_mcap_yi"] >= 50),
                ("micro_lt25", sub_v["real_free_mcap_yi"] < 25),
                ("margin_1", sub_v["margin_elig"] == True),
            ]:
                st = eval_bucket_epoch(sub_v[cond.fillna(False).to_numpy(bool)], bm_v, bd_v)
                vol_diag.append({"grp": gname, "regime": v_lbl, "factor": fnm, "n": st["n"], "sp_pp": st["sp_pp"], "t_val": st["t_val"], "wr": st["wr"]})
    payload = {
        "meta": {"panel_rows": int(len(df)), "n_buckets": len(buckets), "n_cells": int(len(res_df)),
                 "n_passing_cells": int(len(valid)), "n_actionable_cells": int(len(actionable)),
                 "n_dedup_factors": int(len(dedup)), "elapsed_sec": round(time.time() - t0, 1), "fee_rt": 0.0080},
        "base_summary": base_summary,
        "dim_shift_counts": dim_counts,
        "vol13T_regime_diagnostic": vol_diag,
        "diag_5m_covered_subset": diag_5m,
        "top25": top25.replace({np.nan: None}).to_dict(orient="records"),
        "all_passing_dedup": dedup.replace({np.nan: None}).to_dict(orient="records"),
    }
    (OUT_DIR / "era_fresh_scan.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[scan DONE in {time.time()-t0:.1f}s] passing={len(valid)} dedup={len(dedup)} top25={len(top25)}", flush=True)


if __name__ == "__main__":
    main()
