#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_w4_rev_lib.py — Wave 4 Reverse V3.0 Indicator Library:
  - Loads wide + extra + 4to5 auxiliary data (strictly PIT, zero yfinance)
  - Builds 17 core + 4 bonus reverse indicators strictly standardized on IS (no lookahead)
  - Runs Module A (7 single strategies x 4 reverse usages + 5-point perturbation)
  - Runs Module C (Statistical anatomy of Top 10%/15%/20% long-term buckets in 1148 pass & 277 champion)
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import pickle
import sys
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
assert "akshare" not in sys.modules, "FORBIDDEN data lib"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
FUSION = SIM / "backtests_astock" / "v22_cross_v3_fusion_20261201"
P3 = SIM / "backtests_astock" / "v22_grand_convergence_20261126" / "p3_v22_grand_assembly"
UPSTREAM_4TO5 = SIM / "backtests_astock2" / "p3_deep_100" / "w2_4to5_enriched_master.parquet"

if str(FUSION) not in sys.path:
    sys.path.insert(0, str(FUSION))
import _common_eval as ce  # noqa: E402

STRATS = ["1to2", "2to3", "3to4", "4to5", "high", "pry", "20cm"]

SCORECARD_7_ORIG = [
    "rot_score_total",
    "mt_score_total",
    "pol_score_core",
    "v3_theme_score",
    "v3_stock_score",
    "ex_s2_rot1_score",
    "ex_s3_c_score",
]

POISON_8_ORIG = [
    "v3_f_ind_rep_z",
    "v3_f_heat_mainline_z120",
    "v3_f_us_bkt_r20",
    "v3_f_heat_inst_lead",
    "v3_f_sw2_desoe_20d",
    "v3_f_sw2_amt_share_5d",
    "v3_retail_lag_pct",
    "ex_info_smooth_60",
]

BONUS_4_ORIG = [
    "t1fix_s3_c_score",
    "v3_upsh_1d",
    "v3_upsh_5d",
    "v3_xq_surge",
]

ALL3_BASE = ["rot_score_total", "mt_score_total", "pol_score_core"]


def compute_t1fix_s3_c(df: pd.DataFrame) -> np.ndarray:
    """Recompute S3_C replacing T-2 ex_sw2_inst_lead3_t1 with true T-1 v3_f_heat_inst_lead."""
    hl_fix = pd.to_numeric(df["v3_f_heat_inst_lead"], errors="coerce").to_numpy(np.float64)
    hl_old = pd.to_numeric(df["ex_sw2_inst_lead3_t1"], errors="coerce").to_numpy(np.float64)
    hl_pos = np.isfinite(hl_fix) & (hl_fix >= 0.0)
    s3_r4_old = np.where(np.isfinite(hl_old), np.where(hl_old >= 0.5, 12, np.where(hl_old > 0, 6, -12)), -6)
    s3_r4_new = np.where(np.isfinite(hl_fix), np.where(hl_fix >= 0.5, 12, np.where(hl_fix > 0, 6, -12)), -6)
    t5_rk = pd.to_numeric(df["ex_sw2_t5_rk20"], errors="coerce").to_numpy(np.float64)
    g5_old = np.where(
        (t5_rk <= 5) & np.isfinite(hl_old) & (hl_old >= 0), 12,
        np.where((t5_rk <= 12) & np.isfinite(hl_old) & (hl_old >= 0), 6, np.where(t5_rk <= 25, 0, -10)),
    )
    g5_new = np.where((t5_rk <= 5) & hl_pos, 12, np.where((t5_rk <= 12) & hl_pos, 6, np.where(t5_rk <= 25, 0, -10)))
    fc_f = pd.to_numeric(df["v3_fh_cnt"], errors="coerce").fillna(0.0).to_numpy(np.float64)
    pm_f = pd.to_numeric(df["v3_pm_prev4q_max"], errors="coerce").fillna(0.0).to_numpy(np.float64)
    dist_old = np.isfinite(hl_old) & (hl_old < 0)
    dist_new = np.isfinite(hl_fix) & (hl_fix < 0)
    r9_old = np.where((fc_f >= 200) & (pm_f >= 2), np.where(dist_old, -10, -6), np.where(dist_old & (fc_f >= 120) & (pm_f >= 2), -4, 0))
    r9_new = np.where((fc_f >= 200) & (pm_f >= 2), np.where(dist_new, -10, -6), np.where(dist_new & (fc_f >= 120) & (pm_f >= 2), -4, 0))
    base_s3c = pd.to_numeric(df["ex_s3_c_score"], errors="coerce").to_numpy(np.float64)
    return base_s3c - s3_r4_old + s3_r4_new - g5_old + g5_new - r9_old + r9_new


def load_unified_wide_with_extra() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load wide + extra parquet, verify 0-lookahead, enrich 4to5 scores/aux returns cleanly."""
    wide = pd.read_parquet(FUSION / "data" / "v22_7strats_v3_wide.parquet")
    extra = pd.read_parquet(FUSION / "data" / "v3_extra_derived_factors.parquet")
    key_cols = ["strategy", "sig_date", "buy_date", "code6"]
    assert (wide[key_cols].reset_index(drop=True) == extra[key_cols].reset_index(drop=True)).all().all(), "wide vs extra misalignment"
    assert (wide["sig_date"].dropna() < wide.loc[wide["sig_date"].notna(), "buy_date"]).all(), "PIT violation!"

    df = wide.copy()
    ex_keep = [
        "ex_s2_rot1_score", "ex_s2_rot2_score", "ex_s3_a_score", "ex_s3_b_score",
        "ex_s3_c_score", "ex_s3_v21_score", "ex_info_smooth_60", "ex_sw2_inst_lead3_t1", "ex_sw2_t5_rk20",
    ]
    for c in ex_keep:
        df[c] = extra[c].values
    df["t1fix_s3_c_score"] = compute_t1fix_s3_c(df)

    # Enrich 4to5 passing v22_score from SJ114_7f_DtDefer (keep baseline 17.116 exact)
    with open(P3 / "_cache" / "v22_dirb_ledgers_full.pkl", "rb") as f:
        r45 = pickle.load(f)["ledgers"]["SJ114_7f_DtDefer"]["raw"].copy()
    r45["buy_date"] = pd.to_datetime(r45["buy_date"]).dt.strftime("%Y-%m-%d")
    r45["code6"] = r45["code"].astype(str).str.zfill(6)
    s45_map = dict(zip(zip(r45["buy_date"], r45["code6"]), pd.to_numeric(r45["score"], errors="coerce")))
    m45_p = (df["strategy"] == "4to5") & (df["v22_pass"] == True)
    df.loc[m45_p, "v22_score"] = [
        s45_map.get((b, c), np.nan) for b, c in zip(df.loc[m45_p, "buy_date"], df.loc[m45_p, "code6"])
    ]

    # Auxiliary 4to5 fail pool (read-only from upstream w2_4to5_enriched_master.parquet)
    aux_4to5_fail = pd.DataFrame()
    if UPSTREAM_4TO5.exists():
        df45 = pd.read_parquet(UPSTREAM_4TO5)
        df45["buy_date"] = pd.to_datetime(df45["buy_date"]).dt.strftime("%Y-%m-%d")
        df45["code6"] = df45["code"].astype(str).str.zfill(6)
        sub45 = df[(df["strategy"] == "4to5") & (~df["v22_pass"])].copy()
        sub45 = sub45.merge(
            df45[["buy_date", "code6", "d4_v34_score", "ret_B6_auc_sweet_2_7_E4_F61_high_dragon_handoff", "ret_B1_open_all_E4_F61_high_dragon_handoff"]],
            on=["buy_date", "code6"], how="left",
        )
        sub45["v22_score"] = pd.to_numeric(sub45["d4_v34_score"], errors="coerce")
        sub45["net_ret_b6"] = pd.to_numeric(sub45["ret_B6_auc_sweet_2_7_E4_F61_high_dragon_handoff"], errors="coerce")
        sub45["net_ret_b1"] = pd.to_numeric(sub45["ret_B1_open_all_E4_F61_high_dragon_handoff"], errors="coerce")
        aux_4to5_fail = sub45

    return df, aux_4to5_fail


def build_reverse_family(
    target_df: pd.DataFrame,
    is_ref_df: pd.DataFrame,
    include_bonus: bool = True,
) -> tuple[pd.DataFrame, list[dict]]:
    """
    Construct the full Reverse Indicator Family on `target_df` using ONLY `is_ref_df` for mean/std standardization.
    Convention:
      - `orig_col`: higher = stronger long-term score / hotter / more crowded
      - `rev_col = -orig_col`: higher = lower long-term score / colder / less crowded (contrarian preference)
    """
    out = target_df.copy()
    specs: list[dict] = []

    def _is_mu_sd(col: str) -> tuple[float, float]:
        s = pd.to_numeric(is_ref_df[col], errors="coerce").dropna()
        if len(s) < 5:
            return 0.0, 1.0
        mu = float(s.mean())
        sd = float(s.std(ddof=1))
        return mu, (sd if sd > 1e-9 else 1.0)

    # 1. 7 original scorecards (+ bonus)
    for col in SCORECARD_7_ORIG:
        rc = f"rev_{col}"
        out[rc] = -pd.to_numeric(out[col], errors="coerce")
        specs.append({"name": rc, "orig_col": col, "rev_col": rc, "family": "SCORECARD_7", "is_core": True})

    # 2. Equal-weight 3-system reverse composite: rev_v3_all3 = -(z(rot) + z(mt) + z(pol))
    z_sum = np.zeros(len(out), dtype=np.float64)
    z_cnt = np.zeros(len(out), dtype=np.float64)
    for col in ALL3_BASE:
        mu, sd = _is_mu_sd(col)
        v = pd.to_numeric(out[col], errors="coerce").to_numpy(np.float64)
        ok = np.isfinite(v)
        z_sum[ok] += (v[ok] - mu) / sd
        z_cnt[ok] += 1.0
    orig_all3 = np.where(z_cnt > 0, z_sum, np.nan)
    out["orig_v3_all3"] = orig_all3
    out["rev_v3_all3"] = -orig_all3
    specs.append({"name": "rev_v3_all3", "orig_col": "orig_v3_all3", "rev_col": "rev_v3_all3", "family": "COMP_ALL3", "is_core": True})

    # 3. 8 core negative long-term factors + rev_poison_comp
    z_psum = np.zeros(len(out), dtype=np.float64)
    z_pcnt = np.zeros(len(out), dtype=np.float64)
    for col in POISON_8_ORIG:
        rc = f"rev_{col}"
        v = pd.to_numeric(out[col], errors="coerce")
        out[rc] = -v
        mu, sd = _is_mu_sd(col)
        va = v.to_numpy(np.float64)
        ok = np.isfinite(va)
        z_psum[ok] += (va[ok] - mu) / sd
        z_pcnt[ok] += 1.0
        specs.append({"name": rc, "orig_col": col, "rev_col": rc, "family": "POISON_8", "is_core": True})

    orig_poison = np.where(z_pcnt > 0, z_psum / z_pcnt, np.nan)
    out["orig_poison_comp"] = orig_poison
    out["rev_poison_comp"] = -orig_poison
    specs.append({"name": "rev_poison_comp", "orig_col": "orig_poison_comp", "rev_col": "rev_poison_comp", "family": "COMP_POISON", "is_core": True})

    if include_bonus:
        for col in BONUS_4_ORIG:
            if col in out.columns:
                rc = f"rev_{col}"
                out[rc] = -pd.to_numeric(out[col], errors="coerce")
                specs.append({"name": rc, "orig_col": col, "rev_col": rc, "family": "BONUS_T1", "is_core": False})

    return out, specs


def _eval_split_flat(df_raw: pd.DataFrame, rank_col: str = "v22_score", ascending: bool = False) -> dict:
    """Single-slot evaluation returning flat dict across FULL_5Y, IS_21_24H1, OOS_24H2_26, LAST_3Y, Y25_26."""
    d = df_raw.copy()
    if d.empty:
        empty = {"n": 0, "wr": 0.0, "mean": 0.0, "med": 0.0, "plr": 0.0, "nav": 1.0, "ex3_nav": 1.0, "mdd": 0.0, "ew_mean": 0.0, "raw_ew_mean": 0.0, "raw_n": 0}
        return {w: dict(empty) for w in ("FULL_5Y", "IS_21_24H1", "OOS_24H2_26", "LAST_3Y", "Y25_26")}
    if rank_col not in d.columns or d[rank_col].isna().all():
        d["_rk_tmp"] = 0.0
        rk = "_rk_tmp"
    else:
        fillv = 1e12 if ascending else -1e12
        d["_rk_tmp"] = pd.to_numeric(d[rank_col], errors="coerce").fillna(fillv)
        rk = "_rk_tmp"
    slot = ce.sim_single_slot(d, rank_col=rk, ascending=ascending)
    out = {}
    for wname, cond in [
        ("FULL_5Y", slice(None)),
        ("IS_21_24H1", lambda x: x["buy_date"] <= ce.IS_END),
        ("OOS_24H2_26", lambda x: x["buy_date"] >= ce.OOS_START),
        ("LAST_3Y", lambda x: x["buy_date"] >= "2023-11-16"),
        ("Y25_26", lambda x: x["buy_date"] >= "2025-01-01"),
    ]:
        sub_s = slot if cond == slice(None) else slot[cond(slot)]
        sub_r = d if cond == slice(None) else d[cond(d)]
        ev = ce.eval_trades(sub_s)
        ev["raw_ew_mean"] = round(float(sub_r.groupby("buy_date")["net_ret"].mean().mean() * 100.0), 2) if len(sub_r) else 0.0
        ev["raw_n"] = int(len(sub_r))
        out[wname] = ev
    return out


def _beats_base_3w(ev: dict, base: dict) -> bool:
    return (
        ev["IS_21_24H1"]["nav"] > base["IS_21_24H1"]["nav"]
        and ev["OOS_24H2_26"]["nav"] > base["OOS_24H2_26"]["nav"]
        and ev["Y25_26"]["nav"] >= base["Y25_26"]["nav"]
    )


def _calibrate_drop_top_mask(
    vals_all: pd.Series,
    is_mask: pd.Series,
    q_cut: float,
    min_drop_rate: float = 0.01,
    max_drop_rate: float = 0.45,
) -> tuple[Optional[pd.Series], Optional[float], str, float]:
    """
    Calibrate keeping mask when dropping top `q_cut` highest values of `vals_all` strictly on `is_mask`.
    Returns (keep_mask, thr, op_dropped, is_drop_rate). NaN rows are kept unfiltered.
    """
    s_is = pd.to_numeric(vals_all[is_mask], errors="coerce").dropna()
    if len(s_is) < 10 or s_is.nunique() < 2:
        return None, None, "insufficient", 0.0
    thr = float(s_is.quantile(1.0 - q_cut))
    v = pd.to_numeric(vals_all, errors="coerce")
    drop_ge = (v >= thr).fillna(False)
    dr_ge = float((drop_ge & is_mask).sum() / max(1, is_mask.sum()))
    if min_drop_rate <= dr_ge <= max_drop_rate:
        return ~drop_ge, thr, ">=", dr_ge
    drop_gt = (v > thr).fillna(False)
    dr_gt = float((drop_gt & is_mask).sum() / max(1, is_mask.sum()))
    if min_drop_rate <= dr_gt <= max_drop_rate:
        return ~drop_gt, thr, ">", dr_gt
    return None, thr, "tie_collapse", dr_ge


def _perturb_5pt_filter(
    df_p: pd.DataFrame,
    is_mask: pd.Series,
    orig_col: str,
    q_cut: float,
    op_drop: str,
    thr0: float,
    base_ev: dict,
    extra_cond: Optional[pd.Series] = None,
) -> dict:
    """
    Run 5-point +/-10%/+/-20% perturbation via BOTH quantile-grid (q_cut * [0.8..1.2]) and value-grid.
    Returns strict plateau flags and 5-point details.
    """
    s_is = pd.to_numeric(df_p.loc[is_mask, orig_col], errors="coerce").dropna()
    sd_is = float(s_is.std(ddof=1)) if len(s_is) >= 3 else 1.0
    v = pd.to_numeric(df_p[orig_col], errors="coerce")

    def _run_pts(mode: str) -> tuple[bool, list[dict]]:
        pts = []
        all_ok = True
        for pct in (-0.20, -0.10, 0.0, 0.10, 0.20):
            if mode == "q":
                qc = max(0.01, min(0.45, q_cut * (1.0 + pct)))
                t = float(s_is.quantile(1.0 - qc))
            else:
                if abs(thr0) >= 0.35 * sd_is and abs(thr0) > 1e-6:
                    t = thr0 * (1.0 + pct)
                else:
                    t = thr0 + pct * max(sd_is, 1e-6)
            drop_c = ((v >= t) if op_drop == ">=" else (v > t)).fillna(False)
            if extra_cond is not None:
                drop_c = drop_c & extra_cond
            kept = df_p[~drop_c]
            n_is = int((kept["buy_date"] <= ce.IS_END).sum())
            n_oos = int((kept["buy_date"] >= ce.OOS_START).sum())
            if n_is < 6 or n_oos < 6:
                all_ok = False
                pts.append({"pct": f"{pct:+.0%}", "thr": round(t, 5), "ok": False, "nav_5y": 0.0, "nav_is": 0.0, "nav_oos": 0.0, "nav_2526": 0.0})
                continue
            ev = _eval_split_flat(kept, rank_col="v22_score", ascending=False)
            ok = _beats_base_3w(ev, base_ev)
            if not ok:
                all_ok = False
            pts.append({
                "pct": f"{pct:+.0%}", "thr": round(t, 5), "ok": bool(ok),
                "n_5y": ev["FULL_5Y"]["n"], "nav_5y": ev["FULL_5Y"]["nav"],
                "nav_is": ev["IS_21_24H1"]["nav"], "nav_oos": ev["OOS_24H2_26"]["nav"],
                "nav_2526": ev["Y25_26"]["nav"],
            })
        return all_ok, pts

    q_ok, q_pts = _run_pts("q")
    v_ok, v_pts = _run_pts("val")
    return {
        "q_smooth_5of5": bool(q_ok),
        "val_smooth_5of5": bool(v_ok),
        "strict_smooth_5of5": bool(q_ok and v_ok),
        "q_points": q_pts,
        "val_points": v_pts,
    }


def run_module_a_single_strategies(df_all: pd.DataFrame, aux_4to5_fail: pd.DataFrame) -> dict:
    """
    Module A: Scan ALL 7 single strategies x 4 Reverse Usages across the full Reverse Indicator Family.
    """
    summary_by_strat = {}
    strict_winners = []
    near_miss_3w = []
    rescue_standalone_hits = []

    for st in STRATS:
        sub = df_all[df_all["strategy"] == st].copy()
        p = sub[sub["v22_pass"] == True].copy()
        is_p_mask = p["buy_date"] <= ce.IS_END
        is_p_ref = p[is_p_mask].copy()

        # Build reverse family strictly calibrated on IS passing rows of this strategy
        p_rev, specs = build_reverse_family(p, is_p_ref, include_bonus=True)
        is_m = p_rev["buy_date"] <= ce.IS_END
        base_ev = _eval_split_flat(p_rev, rank_col="v22_score", ascending=False)

        # Pre-calc IS mean/std for v22_score & marginal q30/q20/q40
        sc_is = pd.to_numeric(p_rev.loc[is_m, "v22_score"], errors="coerce").dropna()
        mu_v22 = float(sc_is.mean()) if len(sc_is) else 0.0
        sd_v22 = float(sc_is.std(ddof=1)) if len(sc_is) >= 2 and sc_is.std(ddof=1) > 1e-9 else 1.0
        z_v22 = ((pd.to_numeric(p_rev["v22_score"], errors="coerce") - mu_v22) / sd_v22).fillna(0.0)
        q30_v22 = float(sc_is.quantile(0.30)) if len(sc_is) else np.inf
        q20_v22 = float(sc_is.quantile(0.20)) if len(sc_is) else np.inf
        q40_v22 = float(sc_is.quantile(0.40)) if len(sc_is) else np.inf

        # IC table on passing rows (reported using rev_col: positive IC means reverse indicator helps)
        ic_rows = []
        for sp in specs:
            rc, oc = sp["rev_col"], sp["orig_col"]
            x = pd.to_numeric(p_rev[rc], errors="coerce")
            y = pd.to_numeric(p_rev["net_ret"], errors="coerce")
            ok = x.notna() & y.notna()
            oki = ok & is_m
            oko = ok & (~is_m)
            if ok.sum() < 15 or x[ok].nunique() < 2:
                continue
            ic_all, p_all = stats.spearmanr(x[ok], y[ok])
            ic_is = stats.spearmanr(x[oki], y[oki])[0] if (oki.sum() >= 8 and x[oki].nunique() >= 2) else np.nan
            ic_oos = stats.spearmanr(x[oko], y[oko])[0] if (oko.sum() >= 8 and x[oko].nunique() >= 2) else np.nan
            ic_rows.append({
                "indicator": rc, "orig_col": oc, "family": sp["family"], "is_core": sp["is_core"],
                "ic_rev_all": round(float(ic_all), 4), "p_all": float(p_all),
                "ic_rev_is": round(float(ic_is), 4) if np.isfinite(ic_is) else None,
                "ic_rev_oos": round(float(ic_oos), 4) if np.isfinite(ic_oos) else None,
                "pos_same_sign": bool(np.isfinite(ic_is) and np.isfinite(ic_oos) and ic_is > 0 and ic_oos > 0),
            })
        if ic_rows:
            qvals = ce.bh_fdr(np.array([r["p_all"] for r in ic_rows], dtype=float))
            for r, qv in zip(ic_rows, qvals):
                r["q_fdr"] = round(float(qv), 4)
            ic_rows.sort(key=lambda r: (not r["pos_same_sign"], -abs(r["ic_rev_all"])))

        # ---------------- Usage 1: Hard Filter Drop Top 5/10/15/20/25% ----------------
        u1_all = []
        u1_hits = []
        for sp in specs:
            oc, rc = sp["orig_col"], sp["rev_col"]
            for cut_pct in (0.05, 0.10, 0.15, 0.20, 0.25):
                keep_m, thr, op_d, dr_is = _calibrate_drop_top_mask(p_rev[oc], is_m, cut_pct)
                if keep_m is None:
                    continue
                kept = p_rev[keep_m]
                if (kept["buy_date"] <= ce.IS_END).sum() < 8 or (kept["buy_date"] >= ce.OOS_START).sum() < 8:
                    continue
                ev = _eval_split_flat(kept, rank_col="v22_score", ascending=False)
                beats = _beats_base_3w(ev, base_ev)
                rec = {
                    "strategy": st, "usage": "U1_HARD_FILTER", "indicator": rc, "orig_col": oc,
                    "is_core": sp["is_core"], "cut_pct": int(round(cut_pct * 100)),
                    "thr": round(float(thr), 5), "op_drop": op_d, "drop_is_pct": round(dr_is * 100, 1),
                    "beats_3w": bool(beats), "ev": ev,
                }
                u1_all.append(rec)
                if beats:
                    pert = _perturb_5pt_filter(p_rev, is_m, oc, cut_pct, op_d, float(thr), base_ev)
                    rec["pert"] = pert
                    u1_hits.append(rec)
                    near_miss_3w.append(rec)
                    if pert["strict_smooth_5of5"]:
                        strict_winners.append(rec)

        # ---------------- Usage 2: Same-day Reverse Rerank ----------------
        u2_all = []
        u2_hits = []
        n_multi_days = int((p_rev.groupby("buy_date").size() > 1).sum())
        if n_multi_days > 0:
            for sp in specs:
                oc, rc = sp["orig_col"], sp["rev_col"]
                s_is_x = pd.to_numeric(p_rev.loc[is_m, oc], errors="coerce").dropna()
                if len(s_is_x) < 10 or s_is_x.std(ddof=1) < 1e-9:
                    continue
                mu_x, sd_x = float(s_is_x.mean()), float(s_is_x.std(ddof=1))
                z_x = ((pd.to_numeric(p_rev[oc], errors="coerce") - mu_x) / sd_x).fillna(0.0)

                # Test 2a: z(v22) - w*z(v3), 2b: raw v22 - w*z(v3), 2c: pure -v3
                rk_configs = []
                for w in (0.15, 0.30, 0.50, 1.00):
                    rk_configs.append(("z_blend", w, z_v22 - w * z_x))
                    rk_configs.append(("raw_nudge", w, pd.to_numeric(p_rev["v22_score"], errors="coerce").fillna(mu_v22) - w * z_x))
                rk_configs.append(("pure_rev", 99.0, -pd.to_numeric(p_rev[oc], errors="coerce").fillna(mu_x)))

                for rmode, w, rk_ser in rk_configs:
                    tmp = p_rev.assign(_rk=rk_ser)
                    ev = _eval_split_flat(tmp, rank_col="_rk", ascending=False)
                    beats = _beats_base_3w(ev, base_ev)
                    rec = {
                        "strategy": st, "usage": "U2_RERANK", "rerank_mode": rmode, "w": w,
                        "indicator": rc, "orig_col": oc, "is_core": sp["is_core"],
                        "beats_3w": bool(beats), "ev": ev,
                    }
                    u2_all.append(rec)
                    if beats:
                        # 5-point weight perturbation
                        if rmode in ("z_blend", "raw_nudge"):
                            pts = []
                            all_ok = True
                            for pct in (-0.20, -0.10, 0.0, 0.10, 0.20):
                                wp = w * (1.0 + pct)
                                rk_p = (z_v22 - wp * z_x) if rmode == "z_blend" else (pd.to_numeric(p_rev["v22_score"], errors="coerce").fillna(mu_v22) - wp * z_x)
                                ev_p = _eval_split_flat(p_rev.assign(_rk=rk_p), rank_col="_rk", ascending=False)
                                ok_p = _beats_base_3w(ev_p, base_ev)
                                if not ok_p:
                                    all_ok = False
                                pts.append({"pct": f"{pct:+.0%}", "w": round(wp, 4), "ok": bool(ok_p), "nav_5y": ev_p["FULL_5Y"]["nav"], "nav_is": ev_p["IS_21_24H1"]["nav"], "nav_oos": ev_p["OOS_24H2_26"]["nav"], "nav_2526": ev_p["Y25_26"]["nav"]})
                            rec["pert"] = {"strict_smooth_5of5": bool(all_ok), "points": pts}
                        else:
                            rec["pert"] = {"strict_smooth_5of5": True, "points": []}
                        u2_hits.append(rec)
                        near_miss_3w.append(rec)
                        if rec["pert"]["strict_smooth_5of5"]:
                            strict_winners.append(rec)

        # ---------------- Usage 3: Soft Penalty (Marginal v22_score <= q30_IS & Hot Top 15/25%) ----------------
        u3_all = []
        u3_hits = []
        sc_all = pd.to_numeric(p_rev["v22_score"], errors="coerce")
        marg_cond = (sc_all <= q30_v22).fillna(False)
        for sp in specs:
            oc, rc = sp["orig_col"], sp["rev_col"]
            for cut_pct in (0.15, 0.25):
                s_is = pd.to_numeric(p_rev.loc[is_m, oc], errors="coerce").dropna()
                if len(s_is) < 10 or s_is.nunique() < 2:
                    continue
                thr = float(s_is.quantile(1.0 - cut_pct))
                v = pd.to_numeric(p_rev[oc], errors="coerce")
                op_d = ">="
                hot_c = (v >= thr).fillna(False)
                if (hot_c & is_m).mean() > 0.50:
                    op_d = ">"
                    hot_c = (v > thr).fillna(False)
                drop_c = marg_cond & hot_c
                if (drop_c & is_m).sum() < 1 and (drop_c & (~is_m)).sum() < 1:
                    continue
                kept = p_rev[~drop_c]
                if (kept["buy_date"] <= ce.IS_END).sum() < 8 or (kept["buy_date"] >= ce.OOS_START).sum() < 8:
                    continue
                ev = _eval_split_flat(kept, rank_col="v22_score", ascending=False)
                beats = _beats_base_3w(ev, base_ev)
                rec = {
                    "strategy": st, "usage": "U3_SOFT_PENALTY", "indicator": rc, "orig_col": oc,
                    "is_core": sp["is_core"], "cut_pct": int(round(cut_pct * 100)),
                    "thr": round(thr, 5), "op_drop": op_d, "v22_q30": round(q30_v22, 2),
                    "n_dropped_total": int(drop_c.sum()),
                    "beats_3w": bool(beats), "ev": ev,
                }
                u3_all.append(rec)
                if beats:
                    pert = _perturb_5pt_filter(p_rev, is_m, oc, cut_pct, op_d, thr, base_ev, extra_cond=marg_cond)
                    rec["pert"] = pert
                    u3_hits.append(rec)
                    near_miss_3w.append(rec)
                    if pert["strict_smooth_5of5"]:
                        strict_winners.append(rec)

        # ---------------- Usage 4: Reverse Edge Rescue on v22_pass == False (Bottom 10%/20% long-term) ----------------
        u4_all = []
        u4_hits = []
        if st == "4to5":
            f_pool = aux_4to5_fail[aux_4to5_fail["net_ret_b6"].notna()].copy()
            f_pool["net_ret"] = f_pool["net_ret_b6"]
            has_exit = False
        else:
            f_pool = sub[(~sub["v22_pass"]) & sub["net_ret"].notna()].copy()
            has_exit = True

        if len(f_pool) >= 12:
            f_rev, _ = build_reverse_family(f_pool, is_p_ref, include_bonus=True)
            f_is_m = f_rev["buy_date"] <= ce.IS_END
            sc_f_is = pd.to_numeric(f_rev.loc[f_is_m, "v22_score"], errors="coerce")
            # For 4to5, ignore -999 sentinels when picking high-score edge pool
            sc_f_valid = sc_f_is[sc_f_is > -900] if st == "4to5" else sc_f_is.dropna()
            if len(sc_f_valid) >= 8:
                edge_cuts = [("q75_fail", float(sc_f_valid.quantile(0.75))), ("q50_fail", float(sc_f_valid.quantile(0.50)))]
            else:
                edge_cuts = [("all_fail", -1e9)]

            for edge_lbl, sc_thr in edge_cuts:
                near = f_rev[pd.to_numeric(f_rev["v22_score"], errors="coerce") >= sc_thr].copy()
                if len(near) < 10:
                    continue
                near_is_m = near["buy_date"] <= ce.IS_END
                if near_is_m.sum() < 4 or (~near_is_m).sum() < 4:
                    continue
                for sp in specs:
                    oc, rc = sp["orig_col"], sp["rev_col"]
                    s_n_is = pd.to_numeric(near.loc[near_is_m, oc], errors="coerce").dropna()
                    if len(s_n_is) < 4 or s_n_is.nunique() < 2:
                        continue
                    for bot_q in (0.10, 0.20):
                        thr = float(s_n_is.quantile(bot_q))
                        v_n = pd.to_numeric(near[oc], errors="coerce")
                        sel_c = (v_n <= thr).fillna(False)
                        if (sel_c & near_is_m).mean() > 0.45:
                            sel_c = (v_n < thr).fillna(False)
                        resc = near[sel_c]
                        r_is = resc[resc["buy_date"] <= ce.IS_END]
                        r_oos = resc[resc["buy_date"] >= ce.OOS_START]
                        if len(r_is) < 3 or len(r_oos) < 3:
                            continue
                        m_is = float(r_is["net_ret"].mean() * 100.0)
                        m_oos = float(r_oos["net_ret"].mean() * 100.0)
                        wr_is = float((r_is["net_ret"] > 0).mean() * 100.0)
                        wr_oos = float((r_oos["net_ret"] > 0).mean() * 100.0)
                        standalone_ok = (m_is > 0.0 and m_oos > 0.0 and wr_is >= 50.0 and wr_oos >= 50.0)
                        rec_u4 = {
                            "strategy": st, "usage": "U4_RESCUE", "edge_band": edge_lbl, "sc_thr": round(sc_thr, 2),
                            "indicator": rc, "orig_col": oc, "is_core": sp["is_core"],
                            "bot_pct": int(round(bot_q * 100)), "thr": round(thr, 5),
                            "n_is": int(len(r_is)), "n_oos": int(len(r_oos)),
                            "mean_is": round(m_is, 2), "mean_oos": round(m_oos, 2),
                            "wr_is": round(wr_is, 1), "wr_oos": round(wr_oos, 1),
                            "standalone_ok": bool(standalone_ok), "beats_3w": False,
                        }
                        if standalone_ok:
                            rescue_standalone_hits.append(rec_u4)
                        if has_exit and standalone_ok:
                            merged = pd.concat([p_rev, resc], ignore_index=True)
                            ev = _eval_split_flat(merged, rank_col="v22_score", ascending=False)
                            beats = _beats_base_3w(ev, base_ev)
                            rec_u4["ev"] = ev
                            rec_u4["beats_3w"] = bool(beats)
                            if beats:
                                u4_hits.append(rec_u4)
                                near_miss_3w.append(rec_u4)
                        u4_all.append(rec_u4)

        summary_by_strat[st] = {
            "counts": {
                "pass_n": int(len(p_rev)),
                "pass_is": int(is_m.sum()),
                "pass_oos": int((~is_m).sum()),
                "multi_days": n_multi_days,
                "fail_valid_n": int(len(f_pool)),
            },
            "baseline": base_ev,
            "ic_table": ic_rows,
            "u1_tested": len(u1_all), "u1_hits_3w": len(u1_hits), "u1_best_hits": sorted(u1_hits, key=lambda r: -r["ev"]["OOS_24H2_26"]["nav"])[:5],
            "u1_top_oos": sorted(u1_all, key=lambda r: -r["ev"]["OOS_24H2_26"]["nav"])[:5],
            "u2_tested": len(u2_all), "u2_hits_3w": len(u2_hits), "u2_best_hits": sorted(u2_hits, key=lambda r: -r["ev"]["OOS_24H2_26"]["nav"])[:5],
            "u3_tested": len(u3_all), "u3_hits_3w": len(u3_hits), "u3_best_hits": sorted(u3_hits, key=lambda r: -r["ev"]["OOS_24H2_26"]["nav"])[:5],
            "u4_tested": len(u4_all), "u4_standalone_ok": sum(1 for r in u4_all if r["standalone_ok"]),
            "u4_hits_3w": len(u4_hits), "u4_best_hits": u4_hits[:5],
            "u4_top_standalone": sorted([r for r in u4_all if r["standalone_ok"]], key=lambda r: -(r["mean_is"] + r["mean_oos"]))[:5],
        }

    return {
        "by_strategy": summary_by_strat,
        "strict_winners": strict_winners,
        "near_miss_3w": sorted(near_miss_3w, key=lambda r: -r["ev"]["OOS_24H2_26"]["nav"]),
        "rescue_standalone_hits": rescue_standalone_hits,
    }


def run_module_c_anatomy(df_all: pd.DataFrame) -> dict:
    """
    Module C: Statistical anatomy of Top 10%/15%/20% hottest/highest-long-term buckets
    in BOTH the 1,148-trade pass pool and the 277-trade V22.0 champion trajectory.
    """
    p = df_all[df_all["v22_pass"] == True].copy()
    is_p_ref = p[p["buy_date"] <= ce.IS_END].copy()
    p_rev, specs = build_reverse_family(p, is_p_ref, include_bonus=True)
    ch = p_rev[p_rev["in_v22_champion"] == True].copy()

    def _bucket_stats(sub_df: pd.DataFrame) -> dict:
        if sub_df.empty:
            return {"n": 0, "wr": 0.0, "mean": 0.0, "med": 0.0, "plr": 0.0, "is_mean": 0.0, "oos_mean": 0.0, "prod_mult": 1.0}
        r = sub_df["net_ret"].astype(float).to_numpy()
        wins = r[r > 0]
        losses = r[r <= 0]
        plr = float(wins.mean() / abs(losses.mean())) if (len(wins) and len(losses) and abs(losses.mean()) > 1e-9) else (9.99 if len(wins) else 0.0)
        si = sub_df[sub_df["buy_date"] <= "2023-12-31"]["net_ret"]
        so = sub_df[sub_df["buy_date"] >= "2024-01-01"]["net_ret"]
        return {
            "n": int(len(r)),
            "wr": round(float((r > 0).mean() * 100.0), 2),
            "mean": round(float(r.mean() * 100.0), 2),
            "med": round(float(np.median(r) * 100.0), 2),
            "plr": round(plr, 2),
            "is_mean": round(float(si.mean() * 100.0), 2) if len(si) else None,
            "oos_mean": round(float(so.mean() * 100.0), 2) if len(so) else None,
            "prod_mult": round(float(np.prod(1.0 + r)), 4),
        }

    def _top_monsters(sub_df: pd.DataFrame, k: int = 6) -> list[dict]:
        top = sub_df.sort_values("net_ret", ascending=False).head(k)
        return [
            {
                "buy_date": r.buy_date, "code6": r.code6, "name": r.name,
                "strategy": r.strategy, "ret_pct": round(float(r.net_ret) * 100.0, 2),
            }
            for r in top.itertuples(index=False)
        ]

    anatomy_rows = []
    # Focus on all 17 core indicators + t1fix_s3_c_score
    for sp in specs:
        if (not sp["is_core"]) and sp["orig_col"] != "t1fix_s3_c_score":
            continue
        oc = sp["orig_col"]
        entry = {"orig_col": oc, "rev_col": sp["rev_col"], "family": sp["family"], "pass_1148": {}, "champ_277": {}}
        for label, dset in (("pass_1148", p_rev), ("champ_277", ch)):
            v = pd.to_numeric(dset[oc], errors="coerce")
            is_ref_d = dset[dset["buy_date"] <= "2023-12-31"]
            s_is = pd.to_numeric(is_ref_d[oc], errors="coerce").dropna()
            res_q = {}
            for top_pct in (10, 15, 20):
                q = 1.0 - top_pct / 100.0
                thr = float(s_is.quantile(q)) if len(s_is) >= 5 else float(v.dropna().quantile(q))
                m_top = (v >= thr).fillna(False)
                if m_top.mean() > 0.45:
                    m_top = (v > thr).fillna(False)
                top_df = dset[m_top]
                rest_df = dset[~m_top]
                res_q[f"top{top_pct}"] = {
                    "thr_is": round(thr, 4),
                    "top_stats": _bucket_stats(top_df),
                    "rest_stats": _bucket_stats(rest_df),
                    "monsters": _top_monsters(top_df, k=5),
                    "n_ge20pct": int((top_df["net_ret"] >= 0.20).sum()),
                }
            # Also coldest Bottom 20%
            thr_b20 = float(s_is.quantile(0.20)) if len(s_is) >= 5 else float(v.dropna().quantile(0.20))
            m_bot = (v <= thr_b20).fillna(False)
            if m_bot.mean() > 0.45:
                m_bot = (v < thr_b20).fillna(False)
            res_q["bot20"] = {
                "thr_is": round(thr_b20, 4),
                "stats": _bucket_stats(dset[m_bot]),
            }
            entry[label] = res_q
        anatomy_rows.append(entry)

    # Also compute within-strategy Top 15% bucket stats on key negative-IC strategies (20cm, 2to3, pry, 1to2, 3to4)
    per_strat_anatomy = []
    for st in ("20cm", "2to3", "pry", "1to2", "3to4"):
        dset = p_rev[p_rev["strategy"] == st]
        is_d = dset[dset["buy_date"] <= ce.IS_END]
        for oc in ("pol_score_core", "ex_s3_c_score", "mt_score_total", "v3_f_heat_inst_lead", "v3_f_heat_mainline_z120", "v3_retail_lag_pct", "orig_v3_all3", "orig_poison_comp"):
            s_is = pd.to_numeric(is_d[oc], errors="coerce").dropna()
            if len(s_is) < 10 or s_is.nunique() < 2:
                continue
            thr = float(s_is.quantile(0.85))
            v = pd.to_numeric(dset[oc], errors="coerce")
            m_top = (v >= thr).fillna(False)
            if m_top.mean() > 0.45:
                m_top = (v > thr).fillna(False)
            if m_top.sum() < 3:
                continue
            per_strat_anatomy.append({
                "strategy": st, "orig_col": oc, "thr_is85": round(thr, 3),
                "top15": _bucket_stats(dset[m_top]),
                "rest85": _bucket_stats(dset[~m_top]),
                "top_monster": _top_monsters(dset[m_top], k=2),
            })

    return {
        "pass_1148_baseline": _bucket_stats(p_rev),
        "champ_277_baseline": _bucket_stats(ch),
        "indicators": anatomy_rows,
        "per_strat_top15": per_strat_anatomy,
    }
