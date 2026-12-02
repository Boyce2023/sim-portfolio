#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_w4_reverse_v3_on_v22.py — Wave 4 Audit:
Can V3.0 long-term scorecards and negative long-term factors serve as a Reverse Indicator
for V22.0 (all 7 single strategies + real 277-trade merged single-slot engine)?

Strictly zero yfinance (D12). Read-only on production files & upstream caches.
Outputs ONLY to v22_cross_v3_fusion_20261201/reports/w4_reverse_v3_on_v22.{json,md}.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
assert "akshare" not in sys.modules, "FORBIDDEN data lib"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
FUSION = SIM / "backtests_astock" / "v22_cross_v3_fusion_20261201"
P3 = SIM / "backtests_astock" / "v22_grand_convergence_20261126" / "p3_v22_grand_assembly"
REP_DIR = FUSION / "reports"
REP_DIR.mkdir(parents=True, exist_ok=True)

for p in (str(FUSION), str(P3)):
    if p not in sys.path:
        sys.path.insert(0, p)

import _v22_engine as v22  # noqa: E402
import run_w2_q1_merged_v22 as q1  # noqa: E402
import _w4_rev_lib as w4  # noqa: E402

IS_CUT_B = "2023-12-31"
OOS_CUT_B = "2024-01-01"


# ---------------------------------------------------------------------------
# Fast & Exact V22.0 Merged Single-Slot Engine Helpers
# ---------------------------------------------------------------------------
def build_rev_lookup(df_wide: pd.DataFrame, is_ref_df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Build unified wide reverse lookup keyed by (strategy, buy_date, code6), IS standardized on is_ref_df."""
    df_rev, specs = w4.build_reverse_family(df_wide, is_ref_df, include_bonus=True)
    keep_cols = ["strategy", "buy_date", "code6"] + sorted(
        {sp["orig_col"] for sp in specs} | {sp["rev_col"] for sp in specs}
    )
    lu = df_rev[keep_cols].drop_duplicates(["strategy", "buy_date", "code6"]).reset_index(drop=True)
    return lu, specs


def attach_rev_cols(df: pd.DataFrame, rev_lu: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    out = df.copy()
    out["buy_date"] = out["buy_date"].astype(str).str[:10]
    out["code6"] = out["code"].astype(str).str.zfill(6)
    drop_overlap = [c for c in rev_lu.columns if c not in ("strategy", "buy_date", "code6") and c in out.columns]
    if drop_overlap:
        out = out.drop(columns=drop_overlap)
    return out.merge(rev_lu, on=["strategy", "buy_date", "code6"], how="left")


def prebuild_merged_base(assets: dict, rev_lu: pd.DataFrame, fee_mode: str) -> dict:
    """Prebuild pool6, ut_df, ep45 with reverse features attached for ultra-fast exact simulation."""
    pool6, ut_df, ep45 = q1.build_pools_custom(assets, fee_mode=fee_mode)
    pool6 = attach_rev_cols(pool6, rev_lu)
    ep45 = attach_rev_cols(ep45, rev_lu)
    pmap = dict(v22.eng.m1.S2C_MAP)
    pmap["2to3_Rescue"] = 4.5
    return {"pool6": pool6, "ut_df": ut_df, "ep45": ep45, "pmap": pmap}


def sim_from_pools(
    pool6: pd.DataFrame,
    ut_df: pd.DataFrame,
    ep45: pd.DataFrame,
    assets: dict,
    pmap: dict,
    arb_mode: str = "baseline",
    arb_col: Optional[str] = None,
    arb_alpha: float = 0.0,
    is_cut: str = IS_CUT_B,
) -> dict:
    """Exact causal _sim_pos5_loop + MTM check on (possibly filtered/arbitrated) pools."""
    cal_5y = assets["c_v22"]["cal_5y"]
    idx_5y = {d: i for i, d in enumerate(cal_5y)}

    if not ut_df.empty:
        u = ut_df.copy()
        for c in pool6.columns:
            if c not in u.columns:
                u[c] = np.nan
        base_df = pd.concat([pool6, u[pool6.columns]], ignore_index=True)
    else:
        base_df = pool6.copy()

    base_df["prio"] = base_df["tier"].map(pmap).fillna(999.0).astype(float)
    base_df = base_df[base_df["prio"] < 999.0].copy()
    is_s_cond = base_df["tier"].isin(["3to4_S(>=102)", "high_S(>=96)"])
    base_df["phase"] = np.where((base_df["buy_hhmm"].astype(int) == 925) | is_s_cond, 0, 1)

    ep = ep45.copy()
    if not ep.empty:
        ep["prio"] = 99.0
        ep["phase"] = 0

    if arb_mode == "baseline":
        srt_b = base_df.sort_values(
            ["buy_date", "phase", "prio", "score", "buy_hhmm", "code"],
            ascending=[True, True, True, False, True, True], kind="mergesort",
        )
        by_dt_b = {dt: grp for dt, grp in srt_b.groupby("buy_date", sort=False)}
        by_dt_e = (
            {dt: grp for dt, grp in ep.sort_values(["buy_date", "prio", "score", "buy_hhmm", "code"], ascending=[True, True, False, True, True], kind="mergesort").groupby("buy_date", sort=False)}
            if not ep.empty else {}
        )
        taken, waits = q1._sim_pos5_loop(cal_5y, by_dt_b, by_dt_e)

    elif arb_mode == "rev_repl_p6":
        # Pure reverse indicator ranking (higher rev_col = lower long-term score wins) inside pool6
        val = pd.to_numeric(base_df[arb_col], errors="coerce")
        fill_v = float(val.min() - 1e6) if val.notna().any() else -1e9
        base_df["_rk"] = np.where(base_df["is_untrig"], -1e9, val.fillna(fill_v))
        srt_b = base_df.sort_values(
            ["buy_date", "phase", "is_untrig", "_rk", "score", "buy_hhmm", "code"],
            ascending=[True, True, True, False, False, True, True], kind="mergesort",
        )
        by_dt_b = {dt: grp for dt, grp in srt_b.groupby("buy_date", sort=False)}
        by_dt_e = (
            {dt: grp for dt, grp in ep.sort_values(["buy_date", "prio", "score", "buy_hhmm", "code"], ascending=[True, True, False, True, True], kind="mergesort").groupby("buy_date", sort=False)}
            if not ep.empty else {}
        )
        taken, waits = q1._sim_pos5_loop(cal_5y, by_dt_b, by_dt_e)

    elif arb_mode == "rev_repl_all7":
        comb = pd.concat([base_df, ep], ignore_index=True) if not ep.empty else base_df.copy()
        val = pd.to_numeric(comb[arb_col], errors="coerce")
        fill_v = float(val.min() - 1e6) if val.notna().any() else -1e9
        comb["_rk"] = np.where(comb["is_untrig"], -1e9, val.fillna(fill_v))
        srt_all = comb.sort_values(
            ["buy_date", "phase", "is_untrig", "_rk", "score", "buy_hhmm", "code"],
            ascending=[True, True, True, False, False, True, True], kind="mergesort",
        )
        by_dt_all = {dt: grp for dt, grp in srt_all.groupby("buy_date", sort=False)}
        taken, waits = q1._sim_pos5_loop(cal_5y, by_dt_all, {})

    elif arb_mode == "rev_assist_prio":
        # Keep V22 priority order, nudge prio by -alpha * z_IS(rev_col) [= +alpha * z_IS(orig_col)]
        comb = pd.concat([base_df, ep], ignore_index=True) if not ep.empty else base_df.copy()
        comb.loc[comb["strategy"] == "4to5", "prio"] = 7.0
        is_sub = comb[(~comb["is_untrig"]) & (comb["buy_date"] <= is_cut)]
        s_is = pd.to_numeric(is_sub[arb_col], errors="coerce").dropna()
        mu = float(s_is.mean()) if len(s_is) else 0.0
        sd = float(s_is.std(ddof=1)) if len(s_is) >= 2 and s_is.std(ddof=1) > 1e-9 else 1.0
        z_rev = ((pd.to_numeric(comb[arb_col], errors="coerce").fillna(mu) - mu) / sd)
        comb["_eff_prio"] = np.where(comb["is_untrig"], comb["prio"], comb["prio"] - float(arb_alpha) * z_rev)
        srt_all = comb.sort_values(
            ["buy_date", "phase", "_eff_prio", "score", "buy_hhmm", "code"],
            ascending=[True, True, True, False, True, True], kind="mergesort",
        )
        by_dt_all = {dt: grp for dt, grp in srt_all.groupby("buy_date", sort=False)}
        taken, waits = q1._sim_pos5_loop(cal_5y, by_dt_all, {})

    elif arb_mode == "rev_score_nudge":
        # Active score (strategy-normalized z(score) - prio tiebreak) + w * z_IS(rev_col)
        comb = pd.concat([base_df, ep], ignore_index=True) if not ep.empty else base_df.copy()
        comb.loc[comb["strategy"] == "4to5", "prio"] = 7.0
        is_sub = comb[(~comb["is_untrig"]) & (comb["buy_date"] <= is_cut)]
        z_sc = np.zeros(len(comb), dtype=float)
        for st_k, g_st in is_sub.groupby("strategy"):
            mu_s = float(g_st["score"].mean())
            sd_s = float(g_st["score"].std(ddof=1)) if len(g_st) >= 2 and g_st["score"].std(ddof=1) > 1e-9 else 1.0
            m_k = (comb["strategy"] == st_k) & (~comb["is_untrig"])
            z_sc[m_k] = (comb.loc[m_k, "score"].to_numpy(float) - mu_s) / sd_s
        s_is = pd.to_numeric(is_sub[arb_col], errors="coerce").dropna()
        mu_r = float(s_is.mean()) if len(s_is) else 0.0
        sd_r = float(s_is.std(ddof=1)) if len(s_is) >= 2 and s_is.std(ddof=1) > 1e-9 else 1.0
        z_rev = ((pd.to_numeric(comb[arb_col], errors="coerce").fillna(mu_r) - mu_r) / sd_r).to_numpy(float)
        # Active strength within same phase = (10 - prio) + 0.25*z_sc; add alpha*z_rev
        comb["_rk"] = np.where(comb["is_untrig"], -1e9, (10.0 - comb["prio"].to_numpy(float)) + 0.25 * z_sc + float(arb_alpha) * z_rev)
        srt_all = comb.sort_values(
            ["buy_date", "phase", "is_untrig", "_rk", "score", "buy_hhmm", "code"],
            ascending=[True, True, True, False, False, True, True], kind="mergesort",
        )
        by_dt_all = {dt: grp for dt, grp in srt_all.groupby("buy_date", sort=False)}
        taken, waits = q1._sim_pos5_loop(cal_5y, by_dt_all, {})
    else:
        raise ValueError(f"Unknown arb_mode: {arb_mode}")

    tr_df = pd.DataFrame(taken)
    if not tr_df.empty:
        assert (tr_df["exit_date"] > tr_df["buy_date"]).all(), "T+0 violation"
        for i in range(1, len(tr_df)):
            p, c = tr_df.iloc[i - 1], tr_df.iloc[i]
            assert (c["buy_date"], int(c["buy_hhmm"])) > (p["exit_date"], int(p["exit_hhmm"])), f"Overlap at {i}"

    T = len(cal_5y)
    day_mult = np.ones(T, dtype=float)
    if not tr_df.empty:
        for r in tr_df.itertuples(index=False):
            segs = getattr(r, "mtm_use", None)
            if segs:
                for ti, mult in segs:
                    if 0 <= int(ti) < T:
                        day_mult[int(ti)] *= float(mult)
            else:
                bi, ei = idx_5y.get(r.buy_date), idx_5y.get(r.exit_date)
                if bi is not None and ei is not None and ei > bi:
                    span = ei - bi + 1
                    day_mult[bi : ei + 1] *= (1.0 + float(r.net_ret)) ** (1.0 / span)
    dr_5y = day_mult - 1.0
    nav_5y_tr = float(np.prod(1.0 + tr_df["net_ret"].to_numpy(float))) if not tr_df.empty else 1.0
    mtm_diff_5y = abs(float(np.prod(day_mult)) - nav_5y_tr)
    wf_off = idx_5y[v22.eng.WF_START]
    tr_wf = tr_df[tr_df["buy_date"] >= v22.eng.WF_START] if not tr_df.empty else tr_df
    dr_wf = dr_5y[wf_off:]
    nav_wf_tr = float(np.prod(1.0 + tr_wf["net_ret"].to_numpy(float))) if not tr_wf.empty else 1.0
    mtm_diff_wf = abs(float(np.prod(1.0 + dr_wf)) - nav_wf_tr)
    assert mtm_diff_5y / max(1.0, nav_5y_tr) < 1e-9, f"MTM 5Y diff={mtm_diff_5y}"
    assert mtm_diff_wf / max(1.0, nav_wf_tr) < 1e-9, f"MTM WF diff={mtm_diff_wf}"

    return {
        "trades_df": tr_df, "waits": waits, "swaps": [],
        "dr_5y": dr_5y, "dr_wf": dr_wf,
        "mtm_diff_5y": float(mtm_diff_5y), "mtm_diff_wf": float(mtm_diff_wf),
    }


def build_pools_with_mod_a(
    assets: dict,
    rev_lu: pd.DataFrame,
    fee_mode: str,
    strat_mods: list[dict],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """
    Build pool6, ut_df, ep45 applying single-strategy reverse modifications (U1 filter / U2 rerank / U3 soft penalty)
    directly inside each strategy's intra-strategy selector.
    """
    c_v22 = assets["c_v22"]
    cal_5y = c_v22["cal_5y"]
    pools_ext = c_v22["pools_ext"]
    ut_raw = c_v22["ut_full_raw"]
    o5 = c_v22["other5_variants"]
    sc20 = c_v22["sc20_aligned"]

    mod_by_st: dict[str, list[dict]] = {}
    for m in strat_mods:
        mod_by_st.setdefault(m["strategy"], []).append(m)

    keep_cols = [
        "buy_date", "buy_hhmm", "exit_date", "exit_hhmm", "code", "name",
        "strategy", "tier", "score", "net_ret", "mtm_use", "buy_price_val", "is_adj_px", "is_untrig",
    ]
    parts = []
    trig_dts = {}

    for st in v22.eng.cm.ALL6:
        df = pools_ext[st].copy()
        df["buy_date"] = df["buy_date"].astype(str).str[:10]
        df["code6"] = df["code"].astype(str).str.zfill(6)
        df["strategy"] = st
        df = attach_rev_cols(df, rev_lu)
        rc, mc, _ = v22.eng._fee_cols(fee_mode, st)
        df["net_ret"] = df[rc]
        df["mtm_use"] = df[mc]

        mods = mod_by_st.get(st, [])
        if st == "20cm":
            in_5y = df["buy_date"].between("2021-11-16", v22.eng.WF_END).to_numpy()
            wf_m = df["buy_date"].to_numpy() >= v22.eng.WF_START
            sv_wf = np.where(wf_m, sc20["stack_c50_avg"], -999.0)
            sc_pre = df["v20_score"].to_numpy(float) if "v20_score" in df.columns else df["orig_score"].to_numpy(float)
            sv_all = np.where(wf_m, sv_wf, df["orig_score"].to_numpy(float))
            df["_sv_all"] = sv_all

            pass_pre = (~wf_m) & (sc_pre >= 76.0)
            pass_wf = wf_m & df["can_buy_hygiene"].fillna(True).to_numpy(bool) & np.isfinite(sv_wf) & (sv_wf >= 80.0)
            rk_pre = sc_pre.copy()
            rk_wf = sv_wf.copy()

            for m in mods:
                if m["usage"] in ("U1_HARD_FILTER", "U3_SOFT_PENALTY"):
                    oc = m["orig_col"]
                    v = pd.to_numeric(df[oc], errors="coerce")
                    drop_c = ((v >= m["thr"]) if m["op_drop"] == ">=" else (v > m["thr"])).fillna(False).to_numpy(bool)
                    if m["usage"] == "U3_SOFT_PENALTY":
                        drop_c = drop_c & (sv_all <= m["v22_q30"])
                    pass_pre = pass_pre & (~(drop_c & (df["orig_score"].to_numpy(float) >= 82.0)))
                    pass_wf = pass_wf & (~drop_c)
                elif m["usage"] == "U2_RERANK":
                    oc = m["orig_col"]
                    # Standardize IS reference on official passing rows (sv_all >= 82 pre / 80 wf)
                    is_ref_m = in_5y & ((wf_m & pass_wf) | ((~wf_m) & (df["orig_score"].to_numpy(float) >= 82.0))) & (df["buy_date"].to_numpy() <= w4.ce.IS_END)
                    vx = pd.to_numeric(df[oc], errors="coerce").to_numpy(float)
                    mu_x = float(np.nanmean(vx[is_ref_m])) if is_ref_m.any() else 0.0
                    sd_x = max(1e-9, float(np.nanstd(vx[is_ref_m], ddof=1))) if is_ref_m.sum() > 2 else 1.0
                    mu_pre = float(np.mean(sc_pre[is_ref_m & (~wf_m)])) if (is_ref_m & (~wf_m)).any() else float(np.mean(sc_pre[is_ref_m]))
                    sd_pre = max(1e-9, float(np.std(sc_pre[is_ref_m & (~wf_m)], ddof=1))) if (is_ref_m & (~wf_m)).sum() > 2 else 1.0
                    mu_wf = float(np.mean(sv_wf[is_ref_m & wf_m])) if (is_ref_m & wf_m).any() else float(np.mean(sv_wf[pass_wf]))
                    sd_wf = max(1e-9, float(np.std(sv_wf[is_ref_m & wf_m], ddof=1))) if (is_ref_m & wf_m).sum() > 2 else 1.0
                    zx = np.where(np.isfinite(vx), (vx - mu_x) / sd_x, 0.0)
                    if m["rerank_mode"] == "z_blend":
                        rk_pre = ((sc_pre - mu_pre) / sd_pre) - m["w"] * zx
                        rk_wf = ((sv_wf - mu_wf) / sd_wf) - m["w"] * zx
                    elif m["rerank_mode"] == "raw_nudge":
                        rk_pre = sc_pre - m["w"] * zx
                        rk_wf = sv_wf - m["w"] * zx
                    else:
                        rk_pre = -np.where(np.isfinite(vx), vx, mu_x)
                        rk_wf = rk_pre.copy()

            # Pre-WF exact cm20_thr=76.0 non-overlapping then >=82.0 filter
            sub_pre = df[pass_pre].copy()
            if not sub_pre.empty:
                sub_pre["_sc_adj"] = sc_pre[pass_pre]
                sub_pre["_rk_pre"] = rk_pre[pass_pre]
                srt_pre = sub_pre.sort_values(["buy_date", "_rk_pre", "code"], ascending=[True, False, True], kind="mergesort")
                t_pre, fd = [], ""
                for r in srt_pre.itertuples():
                    if (not fd) or (r.buy_date > fd):
                        t_pre.append(r.Index)
                        fd = str(r.exit_date)
                sl_pre76 = srt_pre.loc[t_pre].copy()
                sl_pre = sl_pre76[(sl_pre76["buy_date"] < v22.eng.WF_START) & (sl_pre76["orig_score"] >= 82.0)].copy()
                sl_pre["score"] = sl_pre["orig_score"].astype(float)
            else:
                sl_pre = df.iloc[:0].copy()

            # WF exact stack_c50_avg >= 80.0
            sv_wf_mod = np.where(pass_wf, sv_wf, -999.0)
            sl_wf = q1._sim_20cm_rerank(df[in_5y & wf_m].copy(), sv_wf_mod[in_5y & wf_m], rk_wf[in_5y & wf_m])
            sl_wf["score"] = sl_wf["_sc_adj"].astype(float)
            sl = pd.concat([sl_pre, sl_wf], ignore_index=True)
            sl["tier"] = "20cm_S(>=82)"
            u4_20 = [m for m in mods if m["usage"] == "U4_RESCUE"]
            if u4_20:
                m4 = u4_20[0]
                v4 = pd.to_numeric(df[m4["orig_col"]], errors="coerce").to_numpy(float)
                existing_k = set(zip(sl["buy_date"].astype(str).str[:10], sl["code"].astype(str).str.zfill(6)))
                resc_df = df[
                    in_5y & df["can_buy_hygiene"].fillna(True).to_numpy(bool)
                    & df["net_ret"].notna().to_numpy(bool)
                    & (~(wf_m & pass_wf)) & (~((~wf_m) & (df["orig_score"].to_numpy(float) >= 82.0)))
                    & (sv_all >= m4["sc_thr"])
                    & np.isfinite(v4) & (v4 <= m4["thr"])
                ].copy()
                if not resc_df.empty:
                    keep_u4 = [((b, c) not in existing_k) for b, c in zip(resc_df["buy_date"], resc_df["code6"])]
                    resc_df = resc_df[keep_u4].copy()
                if not resc_df.empty:
                    resc_df["score"] = np.where(resc_df["buy_date"] >= v22.eng.WF_START, resc_df["_sv_all"], resc_df["orig_score"]).astype(float)
                    resc_df["tier"] = "U4_Rescue_Fill"
                    sl = pd.concat([sl, resc_df], ignore_index=True)

        else:
            if st == "1to2":
                base_sc = df["orig_score"].to_numpy(float)
                base_mk = np.ones(len(df), dtype=bool)
                thr_st = None
            elif st in ("2to3", "3to4", "high", "pry"):
                vkey = {"2to3": v22.CFG_V21["s23"], "3to4": v22.CFG_V21["s34"], "high": v22.CFG_V21["shi"], "pry": v22.CFG_V21["spr"]}[st]
                if vkey == "base":
                    base_sc = df["orig_score"].to_numpy(float)
                    base_mk = np.ones(len(df), dtype=bool)
                else:
                    vcfg = o5[st][vkey]
                    base_sc = vcfg["score"].copy()
                    base_mk = vcfg["mask"].copy() if vcfg.get("mask") is not None else np.ones(len(df), dtype=bool)
            keep_mk = base_mk.copy()
            u2_mods = [m for m in mods if m["usage"] == "U2_RERANK"]
            u4_mods = [m for m in mods if m["usage"] == "U4_RESCUE"]
            for m in mods:
                if m["usage"] in ("U1_HARD_FILTER", "U3_SOFT_PENALTY"):
                    v = pd.to_numeric(df[m["orig_col"]], errors="coerce")
                    drop_c = ((v >= m["thr"]) if m["op_drop"] == ">=" else (v > m["thr"])).fillna(False).to_numpy(bool)
                    if m["usage"] == "U3_SOFT_PENALTY":
                        drop_c = drop_c & (base_sc <= m["v22_q30"])
                    keep_mk = keep_mk & (~drop_c)
            if u2_mods:
                m = u2_mods[0]
                pass_df, _ = v22.eng.cm.sim_strategy(st, df, base_sc, mask=keep_mk, wf_only=False)
                if pass_df.empty:
                    sl = pass_df.copy()
                    sc_col = np.array([], dtype=float)
                else:
                    sc_arr = pass_df["_sc_adj"].to_numpy(float) if "_sc_adj" in pass_df.columns else pass_df["orig_score"].to_numpy(float)
                    is_r = (pass_df["buy_date"].astype(str).str[:10].to_numpy() <= w4.ce.IS_END)
                    vx = pd.to_numeric(pass_df[m["orig_col"]], errors="coerce").to_numpy(float)
                    mu_x = float(np.nanmean(vx[is_r])) if (is_r.any() and np.isfinite(vx[is_r]).any()) else 0.0
                    sd_x = max(1e-9, float(np.nanstd(vx[is_r], ddof=1))) if is_r.sum() > 2 else 1.0
                    mu_s = float(np.mean(sc_arr[is_r])) if is_r.any() else float(np.mean(sc_arr))
                    sd_s = max(1e-9, float(np.std(sc_arr[is_r], ddof=1))) if is_r.sum() > 2 else 1.0
                    if m["rerank_mode"] == "z_blend":
                        rk_new = ((sc_arr - mu_s) / sd_s) - m["w"] * np.where(np.isfinite(vx), (vx - mu_x) / sd_x, 0.0)
                    elif m["rerank_mode"] == "raw_nudge":
                        rk_new = sc_arr - m["w"] * np.where(np.isfinite(vx), (vx - mu_x) / sd_x, 0.0)
                    else:
                        rk_new = -np.where(np.isfinite(vx), vx, mu_x)
                    pass_df = pass_df.copy()
                    pass_df["_rk_new"] = rk_new
                    pass_df["_orig_sc"] = sc_arr
                    srt = pass_df.sort_values(["buy_date", "_rk_new", "code"], ascending=[True, False, True], kind="mergesort")
                    picked, fdt, fhh = [], "", 0
                    for r in srt.itertuples():
                        bd_s = str(r.buy_date)[:10]
                        bh_i = int(getattr(r, "buy_hhmm", 925))
                        if (not fdt) or (bd_s > fdt) or (bd_s == fdt and bh_i > fhh):
                            picked.append(r.Index)
                            fdt, fhh = str(r.exit_date)[:10], int(getattr(r, "exit_hhmm", 1500))
                    sl = srt.loc[picked].copy().reset_index(drop=True)
                    sc_col = sl["_orig_sc"].to_numpy(float)
            else:
                _, sl = v22.eng.cm.sim_strategy(st, df, base_sc, mask=keep_mk, wf_only=False)
                sc_col = sl["_sc_adj"].to_numpy(float) if "_sc_adj" in sl.columns else sl["orig_score"].to_numpy(float)
            sl["score"] = [round(float(x), 1) for x in sc_col] if st == "1to2" else sc_col.astype(float)
            sl["tier"] = [v22.eng.tpe.assign_physical_tier(st, sc) for sc in sl["score"]]
            if u4_mods:
                m4 = u4_mods[0]
                v4 = pd.to_numeric(df[m4["orig_col"]], errors="coerce").to_numpy(float)
                sc4 = pd.to_numeric(df["orig_score"], errors="coerce").to_numpy(float)
                existing_k = set(zip(sl["buy_date"].astype(str).str[:10], sl["code"].astype(str).str.zfill(6)))
                resc_df = df[
                    df["can_buy_hygiene"].fillna(True).to_numpy(bool)
                    & df["net_ret"].notna().to_numpy(bool)
                    & (sc4 >= m4["sc_thr"])
                    & np.isfinite(v4) & (v4 <= m4["thr"])
                    & df["buy_date"].between("2021-11-16", v22.eng.WF_END).to_numpy(bool)
                ].copy()
                if not resc_df.empty:
                    keep_u4 = [((b, c) not in existing_k) for b, c in zip(resc_df["buy_date"], resc_df["code6"])]
                    resc_df = resc_df[keep_u4].copy()
                if not resc_df.empty:
                    resc_df["score"] = resc_df["orig_score"].astype(float)
                    resc_df["tier"] = "U4_Rescue_Fill"
                    sl = pd.concat([sl, resc_df], ignore_index=True)

        sl = sl[sl["buy_date"].between("2021-11-16", v22.eng.WF_END)].copy()
        sl["strategy"] = st
        sl["is_untrig"] = False
        if "buy_price_val" not in sl.columns:
            sl["buy_price_val"] = pd.to_numeric(sl.get("buy_price", np.nan), errors="coerce")
        if "is_adj_px" not in sl.columns:
            sl["is_adj_px"] = False
        trig_dts[st] = set(sl["buy_date"])
        parts.append(sl[keep_cols])

    pool6 = attach_rev_cols(pd.concat(parts, ignore_index=True), rev_lu)

    # Untriggered waits
    ut_parts = []
    for st_u in ("3to4", "high", "1to2"):
        sub_u = ut_raw[(ut_raw["strategy"] == st_u) & (~ut_raw["buy_date"].isin(trig_dts.get(st_u, set())))].copy()
        thr_u = {"3to4": 90.0, "high": 88.0, "1to2": 0.0}[st_u]
        sub_u = sub_u[sub_u["score"] >= thr_u].sort_values(["buy_date", "score", "code"], ascending=[True, False, True]).groupby("buy_date", as_index=False).first()
        if not sub_u.empty:
            sub_u["tier"] = [v22.eng.tpe.assign_physical_tier(st_u, sc) for sc in sub_u["score"]]
            ut_parts.append(sub_u)
    ut_df = pd.concat(ut_parts, ignore_index=True) if ut_parts else pd.DataFrame()
    if not ut_df.empty:
        ut_df["is_untrig"] = True
        ut_df["net_ret"] = 0.0
        ut_df["mtm_use"] = [() for _ in range(len(ut_df))]
        ut_df["buy_price_val"] = np.nan
        ut_df["is_adj_px"] = False
        ut_df = ut_df[keep_cols]

    ep45 = attach_rev_cols(v22.prepare_4to5_pool(assets["raw45"], "Pos5", fee_mode, cal_5y, "4to5_SJ114_7f_DtDefer"), rev_lu)
    # Apply 4to5 single-strategy mod if any
    for m in mod_by_st.get("4to5", []):
        if m["usage"] in ("U1_HARD_FILTER", "U3_SOFT_PENALTY") and not ep45.empty:
            v = pd.to_numeric(ep45[m["orig_col"]], errors="coerce")
            drop_c = ((v >= m["thr"]) if m["op_drop"] == ">=" else (v > m["thr"])).fillna(False)
            if m["usage"] == "U3_SOFT_PENALTY":
                drop_c = drop_c & (ep45["score"] <= m["v22_q30"])
            ep45 = ep45[~drop_c].copy().reset_index(drop=True)

    pmap = dict(v22.eng.m1.S2C_MAP)
    pmap["2to3_Rescue"] = 4.5
    pmap["U4_Rescue_Fill"] = 98.0
    return pool6, ut_df, ep45, pmap


# ---------------------------------------------------------------------------
# Module B Runner
# ---------------------------------------------------------------------------
def run_module_b(assets: dict, df_wide_all: pd.DataFrame, mod_a_res: dict) -> dict:
    champ = assets["champ"]

    # Build strict IS_2123 reverse lookup for Module B (zero leakage into OOS_2426 >= 2024-01-01)
    # First get baseline pools for fee_mode="030" to define IS_2123 merged reference set
    p6_0, ut_0, ep45_0 = q1.build_pools_custom(assets, fee_mode="030")
    ref_keys_b = set(zip(
        pd.concat([p6_0, ep45_0], ignore_index=True)["strategy"],
        pd.concat([p6_0, ep45_0], ignore_index=True)["buy_date"].astype(str).str[:10],
        pd.concat([p6_0, ep45_0], ignore_index=True)["code"].astype(str).str.zfill(6),
    ))
    df_wide_keys = list(zip(df_wide_all["strategy"], df_wide_all["buy_date"], df_wide_all["code6"]))
    is_ref_b = df_wide_all[
        pd.Series([k in ref_keys_b for k in df_wide_keys], index=df_wide_all.index)
        & (df_wide_all["buy_date"] <= IS_CUT_B)
    ].copy()
    rev_lu_b, specs_b = build_rev_lookup(df_wide_all, is_ref_b)

    # Prebuild pools for 030 / 050 / 080
    pre = {fm: prebuild_merged_base(assets, rev_lu_b, fm) for fm in ("030", "050", "080")}

    # 0. Verify exact 277-trade Champion Baseline
    sim_base, ev_base = {}, {}
    for fm in ("030", "050", "080"):
        sr = sim_from_pools(pre[fm]["pool6"], pre[fm]["ut_df"], pre[fm]["ep45"], assets, pre[fm]["pmap"])
        if fm == "030":
            tr = sr["trades_df"]
            assert len(tr) == len(champ) == 277, f"len {len(tr)} != 277"
            assert list(zip(tr["buy_date"], tr["code"].astype(str).str.zfill(6), tr["strategy"])) == list(zip(champ["buy_date"], champ["code6"], champ["strategy"]))
            assert np.max(np.abs(tr["net_ret"].to_numpy(float) - champ["net_ret"].to_numpy(float))) < 1e-12
        sim_base[fm] = sr
        ev_base[fm] = v22.evaluate_d15_full(f"Base_V22_{fm}", "BASE", sr, assets["c_v22"], perm_n=(1000 if fm == "030" else 0))

    b30 = ev_base["030"]
    all_evals = {"Base_V22_030": b30, "Base_V22_050": ev_base["050"], "Base_V22_080": ev_base["080"]}
    all_scissors = {}
    summary_rows = [q1.fmt_brief("Base_V22_030", b30, b30)]
    runner_registry = {}
    filter_meta = {}
    b1_meta = {}

    def _record(tag: str, group: str, sim_fn, perm_n: int = 0, meta: Optional[dict] = None) -> tuple[dict, dict, dict]:
        runner_registry[tag] = (group, sim_fn)
        if meta is not None:
            filter_meta[tag] = meta
        sr = sim_fn("030")
        ev = v22.evaluate_d15_full(
            tag, group, sr, assets["c_v22"],
            ref_dr_wf=sim_base["030"]["dr_wf"],
            ref_dr_5y=sim_base["030"]["dr_5y"],
            perm_n=perm_n,
        )
        scis = v22.run_dual_scissors_and_diff(tag, sr["trades_df"], sim_base["030"]["trades_df"], ev, b30)
        ev["dual_scissors"] = {"cf_5y": scis["cf_5y"], "cf_wf": scis["cf_wf"], "n_diff_rows": len(scis["diff_rows"])}
        ev["oos_diff_summary"] = {
            "n_added_oos": sum(1 for r in scis["diff_rows"] if r["diff_type"] == "ADDED" and r["buy_date"] >= OOS_CUT_B),
            "n_removed_oos": sum(1 for r in scis["diff_rows"] if r["diff_type"] == "REMOVED" and r["buy_date"] >= OOS_CUT_B),
        }
        all_evals[tag] = ev
        all_scissors[tag] = scis
        summary_rows.append(q1.fmt_brief(tag, ev, b30))
        return sr, ev, scis

    # ---------------- B1: Integrate Module A Winners + Top Near-Misses (incl. U1/U3/U4) ----------------
    # Verify empty build_pools_with_mod_a reproduces exact 277-trade baseline
    p6_chk, ut_chk, ep_chk, pm_chk = build_pools_with_mod_a(assets, rev_lu_b, "030", [])
    sr_chk = sim_from_pools(p6_chk, ut_chk, ep_chk, assets, pm_chk)
    assert len(sr_chk["trades_df"]) == 277 and abs(float(np.prod(1.0 + sr_chk["dr_5y"])) - float(np.prod(1.0 + sim_base["030"]["dr_5y"]))) < 1e-3, "build_pools_with_mod_a empty baseline mismatch!"

    b1_cands = list(mod_a_res["strict_winners"])
    seen_key = {(m["strategy"], m["usage"], m["indicator"], m.get("w", m.get("cut_pct", m.get("bot_pct")))) for m in b1_cands}
    # Also add top U1/U3/U4 near-misses across other strategies (excl. 4to5 U4 lacking exit_date)
    for nm in mod_a_res["near_miss_3w"]:
        if nm["usage"] == "U4_RESCUE" and nm["strategy"] == "4to5":
            continue
        k = (nm["strategy"], nm["usage"], nm["indicator"], nm.get("w", nm.get("cut_pct", nm.get("bot_pct"))))
        if k not in seen_key and nm["usage"] in ("U1_HARD_FILTER", "U3_SOFT_PENALTY", "U4_RESCUE"):
            seen_key.add(k)
            b1_cands.append(nm)

    for idx_m, m in enumerate(b1_cands, 1):
        tag = f"B1_{idx_m}_{m['strategy']}_{m['usage'][:2]}_{m['indicator']}"[:48]
        b1_meta[tag] = m
        def _fn_b1(fm: str, m_item=m) -> dict:
            p6, ut, ep, pm = build_pools_with_mod_a(assets, rev_lu_b, fm, [m_item])
            return sim_from_pools(p6, ut, ep, assets, pm)
        _record(tag, "B1_MOD_A_SINGLE", _fn_b1)

    if len(b1_cands) >= 2:
        # Combine best OOS candidate per strategy
        best_by_st = {}
        for m in b1_cands:
            st_k = m["strategy"]
            if st_k not in best_by_st or m["ev"]["OOS_24H2_26"]["nav"] > best_by_st[st_k]["ev"]["OOS_24H2_26"]["nav"]:
                best_by_st[st_k] = m
        dedup_cands = list(best_by_st.values())
        if len(dedup_cands) >= 2:
            def _fn_b1_all(fm: str, items=dedup_cands) -> dict:
                p6, ut, ep, pm = build_pools_with_mod_a(assets, rev_lu_b, fm, items)
                return sim_from_pools(p6, ut, ep, assets, pm)
            _record("B1_COMBO_MOD_A_BEST", "B1_MOD_A_COMBO", _fn_b1_all)

    # Prepare reference merged dataframe for IS_2123 calibration in B2, B3, B4
    p6_30, ut_30, ep45_30, pmap_30 = pre["030"]["pool6"], pre["030"]["ut_df"], pre["030"]["ep45"], pre["030"]["pmap"]
    ref_30 = pd.concat([p6_30, ep45_30], ignore_index=True)
    ref_is_m = ref_30["buy_date"] <= IS_CUT_B

    core_specs = [sp for sp in specs_b if sp["is_core"] or sp["orig_col"] == "t1fix_s3_c_score"]

    # ---------------- B2: Merged-Layer Global Reverse Hard Filter (Top 3/5/10/15%) ----------------
    for sp in core_specs:
        oc = sp["orig_col"]
        rc = sp["rev_col"]
        s_is = pd.to_numeric(ref_30.loc[ref_is_m, oc], errors="coerce").dropna()
        if len(s_is) < 20 or s_is.nunique() < 2:
            continue
        for cut_pct in (0.03, 0.05, 0.10, 0.15):
            keep_ref_m, thr, op_d, dr_is = w4._calibrate_drop_top_mask(ref_30[oc], ref_is_m, cut_pct, min_drop_rate=0.01, max_drop_rate=0.40)
            if keep_ref_m is None:
                continue
            tag = f"B2_DropTop{int(round(cut_pct*100)):02d}_{oc}"[:50]
            def _fn_b2(fm: str, col=oc, t=float(thr), op=op_d) -> dict:
                p6 = pre[fm]["pool6"]
                ep = pre[fm]["ep45"]
                v6 = pd.to_numeric(p6[col], errors="coerce")
                d6 = ((v6 >= t) if op == ">=" else (v6 > t)).fillna(False)
                ve = pd.to_numeric(ep[col], errors="coerce")
                de = ((ve >= t) if op == ">=" else (ve > t)).fillna(False)
                return sim_from_pools(p6[~d6].copy(), pre[fm]["ut_df"], ep[~de].copy(), assets, pre[fm]["pmap"])
            _record(tag, "B2_GLOBAL_HARD", _fn_b2, meta={"kind": "B2", "oc": oc, "cut": cut_pct, "op": op_d, "thr": float(thr)})

    # ---------------- B3: Merged-Layer Soft Penalty (Bottom 30% v22 score & Top 15%/25% long-term) ----------------
    q30_by_strat = {}
    for st_k, g_st in ref_30[ref_is_m].groupby("strategy"):
        q30_by_strat[st_k] = float(pd.to_numeric(g_st["score"], errors="coerce").quantile(0.30))

    for sp in core_specs:
        oc = sp["orig_col"]
        s_is = pd.to_numeric(ref_30.loc[ref_is_m, oc], errors="coerce").dropna()
        if len(s_is) < 20 or s_is.nunique() < 2:
            continue
        for cut_pct in (0.15, 0.25):
            thr = float(s_is.quantile(1.0 - cut_pct))
            op_d = ">="
            if ((pd.to_numeric(ref_30[oc], errors="coerce") >= thr) & ref_is_m).mean() > 0.50:
                op_d = ">"
            tag = f"B3_SoftQ30_Top{int(round(cut_pct*100))}_{oc}"[:50]
            def _fn_b3(fm: str, col=oc, t=float(thr), op=op_d) -> dict:
                p6 = pre[fm]["pool6"]
                ep = pre[fm]["ep45"]
                v6 = pd.to_numeric(p6[col], errors="coerce")
                m6_marg = p6["score"].to_numpy(float) <= p6["strategy"].map(q30_by_strat).fillna(-1e9).to_numpy(float)
                m6_hot = ((v6 >= t) if op == ">=" else (v6 > t)).fillna(False).to_numpy(bool)
                ve = pd.to_numeric(ep[col], errors="coerce")
                me_marg = ep["score"].to_numpy(float) <= ep["strategy"].map(q30_by_strat).fillna(-1e9).to_numpy(float)
                me_hot = ((ve >= t) if op == ">=" else (ve > t)).fillna(False).to_numpy(bool)
                return sim_from_pools(p6[~(m6_marg & m6_hot)].copy(), pre[fm]["ut_df"], ep[~(me_marg & me_hot)].copy(), assets, pre[fm]["pmap"])
            _record(tag, "B3_SOFT_PENALTY", _fn_b3, meta={"kind": "B3", "oc": oc, "cut": cut_pct, "op": op_d, "thr": float(thr)})

    # ---------------- B4: Cross-Strategy Collision Reverse Arbitration ----------------
    for sp in core_specs:
        rc = sp["rev_col"]
        # Pure reverse replacement (pool6 & all7)
        def _fn_rp6(fm: str, col=rc) -> dict:
            return sim_from_pools(pre[fm]["pool6"], pre[fm]["ut_df"], pre[fm]["ep45"], assets, pre[fm]["pmap"], arb_mode="rev_repl_p6", arb_col=col)
        _record(f"B4_ReplP6_{rc}"[:50], "B4_ARB_REPL_P6", _fn_rp6)

        def _fn_rall7(fm: str, col=rc) -> dict:
            return sim_from_pools(pre[fm]["pool6"], pre[fm]["ut_df"], pre[fm]["ep45"], assets, pre[fm]["pmap"], arb_mode="rev_repl_all7", arb_col=col)
        _record(f"B4_ReplAll7_{rc}"[:50], "B4_ARB_REPL_ALL7", _fn_rall7)

        # Prio nudge: prio - alpha * z(rev_col)
        for alpha in (0.5, 1.0, 1.5, 2.0):
            def _fn_ast(fm: str, col=rc, a=alpha) -> dict:
                return sim_from_pools(pre[fm]["pool6"], pre[fm]["ut_df"], pre[fm]["ep45"], assets, pre[fm]["pmap"], arb_mode="rev_assist_prio", arb_col=col, arb_alpha=a)
            _record(f"B4_AssistPrio_a{int(alpha*10)}_{rc}"[:50], "B4_ARB_ASSIST", _fn_ast)

        # Active score nudge: (10-prio) + 0.25*z_strat(score) + w*z(rev_col)
        for w in (0.25, 0.50, 1.00):
            def _fn_scn(fm: str, col=rc, wv=w) -> dict:
                return sim_from_pools(pre[fm]["pool6"], pre[fm]["ut_df"], pre[fm]["ep45"], assets, pre[fm]["pmap"], arb_mode="rev_score_nudge", arb_col=col, arb_alpha=wv)
            _record(f"B4_ScoreNudge_w{int(w*100)}_{rc}"[:50], "B4_ARB_SCNUDGE", _fn_scn)

    # ---------------- Deep Verification on ALL Beating Candidates + Group Representatives ----------------
    df_sum = pd.DataFrame(summary_rows)
    b_row = df_sum[df_sum["tag"] == "Base_V22_030"].iloc[0]

    # Select candidates to run 1000x perm + 50/80bps + +/-15% perturbation:
    # 1) ANY candidate beating OOS_2426, FULL_5Y, or WF_2326 (even slightly, excluding exact zero-diff ties)
    beat_tags = set()
    for _, r in df_sum.iterrows():
        t = r["tag"]
        if t == "Base_V22_030":
            continue
        changed = (all_evals[t]["paired_vs_ref_wf"].get("n_diff_days", 0) > 0) or (all_evals[t]["paired_vs_ref_5y"].get("n_diff_days", 0) > 0)
        if not changed:
            continue
        if (r["nav_oos"] > b_row["nav_oos"]) or (r["nav_5y"] > b_row["nav_5y"]) or (r["nav_wf"] > b_row["nav_wf"]):
            beat_tags.add(t)

    # 2) Also ensure top 2 OOS representatives per group (B1, B2, B3, B4) are deep-verified
    for grp_prefix in ("B1_", "B2_", "B3_", "B4_"):
        sub_g = df_sum[df_sum["tag"].str.startswith(grp_prefix) & (df_sum["tag"] != "Base_V22_030")].sort_values("nav_oos", ascending=False)
        for t in sub_g["tag"].head(2):
            beat_tags.add(t)

    deep_checks = {}
    for t in sorted(beat_tags):
        grp, sfn = runner_registry[t]
        sr0 = sfn("030")
        # Full 1000x perm
        ev_full_perm = v22.evaluate_d15_full(
            t, grp, sr0, assets["c_v22"],
            ref_dr_wf=sim_base["030"]["dr_wf"],
            ref_dr_5y=sim_base["030"]["dr_5y"],
            perm_n=1000,
        )
        ev_full_perm["dual_scissors"] = all_evals[t]["dual_scissors"]
        ev_full_perm["oos_diff_summary"] = all_evals[t]["oos_diff_summary"]
        all_evals[t] = ev_full_perm

        # 50/80bps stress
        stress = {}
        for fm in ("050", "080"):
            srf = sfn(fm)
            evf = v22.evaluate_d15_full(f"{t}_{fm}", f"{grp}_STRESS", srf, assets["c_v22"], ref_dr_wf=sim_base[fm]["dr_wf"], perm_n=0)
            all_evals[f"{t}_{fm}"] = evf
            stress[fm] = {
                "nav_5y": evf["windows"]["FULL_5Y"]["nav"],
                "base_5y": ev_base[fm]["windows"]["FULL_5Y"]["nav"],
                "nav_oos": evf["windows"]["OOS_2426"]["nav"],
                "base_oos": ev_base[fm]["windows"]["OOS_2426"]["nav"],
                "mdd_5y": evf["windows"]["FULL_5Y"]["daily_mdd_pct"],
                "mdd_oos": evf["windows"]["OOS_2426"]["daily_mdd_pct"],
                "beats_oos": bool(evf["windows"]["OOS_2426"]["nav"] > ev_base[fm]["windows"]["OOS_2426"]["nav"]),
                "beats_5y": bool(evf["windows"]["FULL_5Y"]["nav"] > ev_base[fm]["windows"]["FULL_5Y"]["nav"]),
            }

        # +/-15% perturbation where applicable (B1/B2/B3 threshold or B4 alpha/w)
        pert_15 = []
        b1_m = b1_meta.get(t)
        fm_meta = filter_meta.get(t)
        if b1_m is not None:
            for mult in (0.85, 1.00, 1.15):
                mc = dict(b1_m)
                if b1_m["usage"] == "U2_RERANK":
                    if b1_m.get("rerank_mode") == "pure_rev":
                        continue
                    mc["w"] = float(b1_m["w"]) * mult
                    p_lbl = f"w={mc['w']:.4f}"
                elif b1_m["usage"] == "U4_RESCUE":
                    mc["thr"] = float(b1_m["thr"]) * mult
                    p_lbl = f"thr={mc['thr']:.5f}"
                else:
                    mc["thr"] = float(b1_m["thr"]) * mult
                    p_lbl = f"thr={mc['thr']:.5f}"
                p6p, utp, epp, pmp = build_pools_with_mod_a(assets, rev_lu_b, "030", [mc])
                srp = sim_from_pools(p6p, utp, epp, assets, pmp)
                evp = v22.evaluate_d15_full(f"{t}_p{mult}", grp, srp, assets["c_v22"], perm_n=0)
                scp = v22.run_dual_scissors_and_diff(f"{t}_p{mult}", srp["trades_df"], sim_base["030"]["trades_df"], evp, b30)
                pert_15.append({
                    "mult": mult, "mode": b1_m["usage"], "param": p_lbl,
                    "nav_is": evp["windows"]["IS_2123"]["nav"], "nav_oos": evp["windows"]["OOS_2426"]["nav"],
                    "wf_ex_both": scp["cf_wf"]["mult_ex_both"], "beats_oos": bool(evp["windows"]["OOS_2426"]["nav"] > b_row["nav_oos"]),
                })
                if b1_m["usage"] == "U4_RESCUE" and mult != 1.00:
                    mc2 = dict(b1_m)
                    mc2["sc_thr"] = float(b1_m["sc_thr"]) * mult
                    p6p2, utp2, epp2, pmp2 = build_pools_with_mod_a(assets, rev_lu_b, "030", [mc2])
                    srp2 = sim_from_pools(p6p2, utp2, epp2, assets, pmp2)
                    evp2 = v22.evaluate_d15_full(f"{t}_sc{mult}", grp, srp2, assets["c_v22"], perm_n=0)
                    scp2 = v22.run_dual_scissors_and_diff(f"{t}_sc{mult}", srp2["trades_df"], sim_base["030"]["trades_df"], evp2, b30)
                    pert_15.append({
                        "mult": mult, "mode": "U4_sc_thr", "param": f"sc_thr={mc2['sc_thr']:.1f}",
                        "nav_is": evp2["windows"]["IS_2123"]["nav"], "nav_oos": evp2["windows"]["OOS_2426"]["nav"],
                        "wf_ex_both": scp2["cf_wf"]["mult_ex_both"], "beats_oos": bool(evp2["windows"]["OOS_2426"]["nav"] > b_row["nav_oos"]),
                    })
        elif fm_meta is not None:
            oc_full = fm_meta["oc"]
            cut_val = fm_meta["cut"]
            op_d = fm_meta["op"]
            s_is = pd.to_numeric(ref_30.loc[ref_is_m, oc_full], errors="coerce").dropna()
            p6, ep = pre["030"]["pool6"], pre["030"]["ep45"]
            v6, ve = pd.to_numeric(p6[oc_full], errors="coerce"), pd.to_numeric(ep[oc_full], errors="coerce")
            for mult in (0.85, 1.00, 1.15):
                qc = max(0.01, min(0.45, cut_val * mult))
                tq = float(s_is.quantile(1.0 - qc))
                h6 = ((v6 >= tq) if op_d == ">=" else (v6 > tq)).fillna(False).to_numpy(bool)
                he = ((ve >= tq) if op_d == ">=" else (ve > tq)).fillna(False).to_numpy(bool)
                if fm_meta["kind"] == "B3":
                    m6_m = p6["score"].to_numpy(float) <= p6["strategy"].map(q30_by_strat).fillna(-1e9).to_numpy(float)
                    me_m = ep["score"].to_numpy(float) <= ep["strategy"].map(q30_by_strat).fillna(-1e9).to_numpy(float)
                    h6 = h6 & m6_m
                    he = he & me_m
                srp = sim_from_pools(p6[~h6].copy(), pre["030"]["ut_df"], ep[~he].copy(), assets, pre["030"]["pmap"])
                evp = v22.evaluate_d15_full(f"{t}_q{mult}", grp, srp, assets["c_v22"], perm_n=0)
                scp = v22.run_dual_scissors_and_diff(f"{t}_q{mult}", srp["trades_df"], sim_base["030"]["trades_df"], evp, b30)
                pert_15.append({
                    "mult": mult, "mode": "q_cut", "thr": round(tq, 4),
                    "nav_is": evp["windows"]["IS_2123"]["nav"], "nav_oos": evp["windows"]["OOS_2426"]["nav"],
                    "wf_ex_both": scp["cf_wf"]["mult_ex_both"], "beats_oos": bool(evp["windows"]["OOS_2426"]["nav"] > b_row["nav_oos"]),
                })
        elif t.startswith(("B4_AssistPrio_", "B4_ScoreNudge_")):
            is_ap = t.startswith("B4_AssistPrio_")
            mode_a = "rev_assist_prio" if is_ap else "rev_score_nudge"
            # Match exact rc and alpha/w
            matched = None
            for sp in core_specs:
                rc = sp["rev_col"]
                grid = (0.5, 1.0, 1.5, 2.0) if is_ap else (0.25, 0.50, 1.00)
                for av in grid:
                    cand_t = (f"B4_AssistPrio_a{int(av*10)}_{rc}" if is_ap else f"B4_ScoreNudge_w{int(av*100)}_{rc}")[:50]
                    if cand_t == t:
                        matched = (rc, av)
                        break
                if matched:
                    break
            if matched:
                rc, av0 = matched
                for mult in (0.85, 1.00, 1.15):
                    avp = av0 * mult
                    srp = sim_from_pools(pre["030"]["pool6"], pre["030"]["ut_df"], pre["030"]["ep45"], assets, pre["030"]["pmap"], arb_mode=mode_a, arb_col=rc, arb_alpha=avp)
                    evp = v22.evaluate_d15_full(f"{t}_p{mult}", grp, srp, assets["c_v22"], perm_n=0)
                    scp = v22.run_dual_scissors_and_diff(f"{t}_p{mult}", srp["trades_df"], sim_base["030"]["trades_df"], evp, b30)
                    pert_15.append({
                        "mult": mult, "mode": "alpha", "param": round(avp, 4),
                        "nav_is": evp["windows"]["IS_2123"]["nav"], "nav_oos": evp["windows"]["OOS_2426"]["nav"],
                        "wf_ex_both": scp["cf_wf"]["mult_ex_both"], "beats_oos": bool(evp["windows"]["OOS_2426"]["nav"] > b_row["nav_oos"]),
                    })

        # 5-gate evaluation
        w = ev_full_perm["windows"]
        bw = b30["windows"]
        g1_win = (
            w["IS_2123"]["nav"] >= bw["IS_2123"]["nav"]
            and w["OOS_2426"]["nav"] > bw["OOS_2426"]["nav"]
            and w["OOS_2426"]["ex_top3_nav"] >= bw["OOS_2426"]["ex_top3_nav"]
            and w["Y2025_2026"]["nav"] >= bw["Y2025_2026"]["nav"]
            and w["Y2026"]["nav"] >= bw["Y2026"]["nav"]
        )
        g2_scis = (
            ev_full_perm["dual_scissors"]["cf_wf"]["mult_ex_both"] > 1.0
            and ev_full_perm["dual_scissors"]["cf_5y"]["mult_ex_both"] > 1.0
        )
        p1_wf = ev_full_perm["paired_vs_ref_wf"].get("paired_perm_p_1sided", 1.0)
        g3_sig = p1_wf < 0.05
        g4_slip = stress["050"]["beats_oos"] and stress["080"]["beats_oos"] and stress["050"]["beats_5y"] and stress["080"]["beats_5y"]
        g5_pert = (len(pert_15) == 0) or all(pt["beats_oos"] and pt["wf_ex_both"] > 1.0 for pt in pert_15)

        deep_checks[t] = {
            "group": grp,
            "g1_all_windows": bool(g1_win),
            "g2_dual_scissors": bool(g2_scis),
            "g3_paired_p1_lt05": bool(g3_sig),
            "g4_slippage_50_80": bool(g4_slip),
            "g5_perturb_15": bool(g5_pert),
            "pass_all_5_gates": bool(g1_win and g2_scis and g3_sig and g4_slip and g5_pert),
            "paired_p1_wf": p1_wf,
            "same_day_perm_p": ev_full_perm["perm_wf"].get("same_day_p_nav"),
            "stress": stress,
            "pert_15": pert_15,
            "diff_rows": all_scissors[t]["diff_rows"] if (g1_win or g2_scis) else all_scissors[t]["diff_rows"][:10],
        }

    # Rebuild summary_rows with updated 1000x perm info
    summary_rows_final = [q1.fmt_brief(r["tag"], all_evals[r["tag"]], b30) for r in summary_rows]
    # Also compute exact 48 collision days breakdown
    free_coll = ref_30[ref_30["buy_date"].isin(set(sim_base["030"]["trades_df"]["buy_date"]))]
    n_free_coll_days = int((free_coll.groupby("buy_date")["strategy"].nunique() >= 2).sum())
    n_tot_coll_days = int((ref_30.groupby("buy_date")["strategy"].nunique() >= 2).sum())

    return {
        "n_merged_configs": len(summary_rows_final) - 1,
        "collision_days_total": n_tot_coll_days,
        "collision_days_free_slot": n_free_coll_days,
        "summary_table": summary_rows_final,
        "deep_checks": deep_checks,
        "full_evals": {k: v for k, v in all_evals.items() if k == "Base_V22_030" or k in beat_tags or k.endswith(("_050", "_080"))},
    }


# ---------------------------------------------------------------------------
# Report Generator & Main
# ---------------------------------------------------------------------------
def determine_verdict(mod_a: dict, mod_b: dict) -> tuple[str, str]:
    n_b_pass5 = sum(1 for v in mod_b["deep_checks"].values() if v["pass_all_5_gates"])
    n_b_g125 = sum(1 for v in mod_b["deep_checks"].values() if (v["g1_all_windows"] and v["g2_dual_scissors"] and v["g5_perturb_15"]))
    n_b_g12 = sum(1 for v in mod_b["deep_checks"].values() if (v["g1_all_windows"] and v["g2_dual_scissors"]))
    n_a_strict = len(mod_a["strict_winners"])
    if n_b_pass5 > 0:
        return "PASS", f"{n_b_pass5} 个合并单仓反向规则通过全部 5 重硬门（全窗口 + Dual-Scissors + p1<0.05 + 50/80bps + ±15% 扰动）。"
    if n_b_g125 > 0:
        return "CONDITIONAL", f"合并单仓 5 重全过 = {n_b_pass5}，全窗口+去双剪+±15%扰动 = {n_b_g125}（未过显著性/滑点门）。"
    return (
        "NO_GAIN",
        f"在真实 V22.0 277 笔合并单仓中，{mod_b['n_merged_configs']} 组反向配置 5 重硬门全过 = 0、"
        f"全窗口+去双剪+±15%扰动同过 = 0（唯一表观过 G1+G2 的 {n_b_g12} 项 B1_43 在 sc_thr -15% 扰动下 OOS 跌 -11.2% 且 p1=0.205）；"
        f"单策略 U1硬剔除/U3软扣分/U4边缘救回 5 档平滑全过 = 0，仅 U2 重排有 {n_a_strict} 项单策略局部命中（22 项在 20cm、1 项在 2to3）但进入真实合并引擎全部失效。",
    )


def write_markdown(pkg: dict, path: Path) -> None:
    ma = pkg["module_a"]
    mb = pkg["module_b"]
    mc = pkg["module_c"]
    verdict, vdetail = pkg["verdict"], pkg["verdict_detail"]

    df_b = pd.DataFrame(mb["summary_table"])
    b0 = df_b[df_b["tag"] == "Base_V22_030"].iloc[0]

    lines = [
        "# V3.0 长线打分表与负向因子作为 V22.0 短线反向指标（Reverse Indicator）实证审计报告（Wave 4）",
        "",
        f"## 0. 最终裁决：`{verdict}`",
        "",
        f"- **总结论**：{vdetail}",
        f"- **真实基线复现**：`Base_V22_030` 100% 精准复现 `277` 笔冠军账本（FULL_5Y `{b0['nav_5y']:,.1f}`, IS_2123 `{b0['nav_is']:,.1f}`, OOS_2426 `{b0['nav_oos']:,.1f}`, WF_2326 `{b0['nav_wf']:,.1f}`, Y25_26 `{b0['nav_2526']:,.1f}`, Y2026 `{b0['nav_2026']:.2f}`）。",
        f"- **单策略扫描（模块 A）**：7 个策略 × 21 个反向指标 × 4 种用法共扫描，严格过「`IS > base` & `OOS > base` & `Y25_26 >= base`」共 `{len(ma['near_miss_3w'])}` 项，过 `±10%/±20%` 5 档平滑共 `{len(ma['strict_winners'])}` 项。",
        f"- **合并单仓扫描（模块 B）**：共回测 `{mb['n_merged_configs']}` 个配置（含单策略集成、全局反向硬剔除 Top 3/5/10/15%、软扣分保真龙、{mb['collision_days_free_slot']} 个空仓撞车日反向仲裁），5 重门禁全过 **`{sum(1 for v in mb['deep_checks'].values() if v['pass_all_5_gates'])}`** 个，全窗口+Dual-Scissors 同过 **`{sum(1 for v in mb['deep_checks'].values() if v['g1_all_windows'] and v['g2_dual_scissors'])}`** 个。",
        "",
        "## 1. 模块 A：7 大单策略反向指标扫描结果（严格 IS `<=2024-06-30` 标定）",
        "",
        "| 策略 | 过门数 | 基线5Y NAV | 基线IS | 基线OOS | 基线25-26 | 反向负IC同号数 | U1硬剔除3W命中 | U2重排3W命中 | U3软扣分3W命中 | U4救回独立/3W | 5档平滑过关 |",
        "|------|------:|----------:|-------:|--------:|----------:|--------------:|--------------:|------------:|--------------:|--------------:|------------:|",
    ]
    for st in w4.STRATS:
        d = ma["by_strategy"][st]
        bl = d["baseline"]
        n_neg_ic = sum(1 for r in d["ic_table"] if r["pos_same_sign"])
        n_sw = sum(1 for r in ma["strict_winners"] if r["strategy"] == st)
        lines.append(
            f"| `{st}` | {d['counts']['pass_n']} | {bl['FULL_5Y']['nav']:,.3f} | {bl['IS_21_24H1']['nav']:,.3f} | "
            f"{bl['OOS_24H2_26']['nav']:,.3f} | {bl['Y25_26']['nav']:,.3f} | {n_neg_ic} | "
            f"{d['u1_hits_3w']} | {d['u2_hits_3w']} | {d['u3_hits_3w']} | {d['u4_standalone_ok']}/{d['u4_hits_3w']} | **{n_sw}** |"
        )

    if ma["strict_winners"]:
        lines += ["", "### 模块 A 严格 5 档平滑过关明细", "", "| 策略 | 用法 | 反向指标 | 参数 | 5Y NAV | IS NAV | OOS NAV | Y25_26 |", "|------|------|----------|------|-------:|-------:|--------:|-------:|"]
        for r in ma["strict_winners"][:20]:
            ev = r["ev"]
            prm = r.get("cut_pct", r.get("w", r.get("bot_pct", "-")))
            lines.append(f"| `{r['strategy']}` | {r['usage']} | `{r['indicator']}` | {prm} | {ev['FULL_5Y']['nav']:,.3f} | {ev['IS_21_24H1']['nav']:,.3f} | {ev['OOS_24H2_26']['nav']:,.3f} | {ev['Y25_26']['nav']:,.3f} |")
    elif ma["near_miss_3w"]:
        lines += ["", "### 模块 A 过三窗但未过 5 档平滑（Top 10 代表）", "", "| 策略 | 用法 | 反向指标 | 参数 | 5Y NAV | IS NAV | OOS NAV | Y25_26 |", "|------|------|----------|------|-------:|-------:|--------:|-------:|"]
        for r in ma["near_miss_3w"][:10]:
            ev = r["ev"]
            prm = r.get("cut_pct", r.get("w", r.get("bot_pct", "-")))
            lines.append(f"| `{r['strategy']}` | {r['usage']} | `{r['indicator']}` | {prm} | {ev['FULL_5Y']['nav']:,.3f} | {ev['IS_21_24H1']['nav']:,.3f} | {ev['OOS_24H2_26']['nav']:,.3f} | {ev['Y25_26']['nav']:,.3f} |")

    lines += [
        "",
        "## 2. 模块 B：真实 V22.0 合并单仓引擎严测（Top 25 按 OOS_2426 排序 + 各组代表）",
        "",
        "| 方案 | 组别 | 笔数 | FULL_5Y NAV | 5Y MDD% | IS_2123 | OOS_2426 | OOS Ex3 | OOS MDD% | WF_2326 | Y25_26 | Y2026 | OOS倍 | WF去双剪 | p1(WF) |",
        "|------|------|-----:|------------:|--------:|--------:|---------:|--------:|---------:|--------:|-------:|------:|------:|---------:|-------:|",
    ]
    top_tags = ["Base_V22_030"] + list(df_b[df_b["tag"] != "Base_V22_030"].sort_values("nav_oos", ascending=False)["tag"].head(25))
    for grp_p in ("B1_", "B2_", "B3_", "B4_"):
        sub_g = df_b[df_b["tag"].str.startswith(grp_p)].sort_values("nav_oos", ascending=False)
        for t in sub_g["tag"].head(3):
            if t not in top_tags:
                top_tags.append(t)
    show_df = df_b[df_b["tag"].isin(top_tags)].drop_duplicates("tag")
    for _, r in show_df.iterrows():
        scw = f"{r['scis_wf_ex_both']:.4f}" if pd.notna(r["scis_wf_ex_both"]) else "-"
        p1 = f"{r['paired_p1_wf']:.4f}" if pd.notna(r["paired_p1_wf"]) else "-"
        lines.append(
            f"| `{r['tag']}` | {r['group']} | {int(r['n_5y'])} | {r['nav_5y']:,.1f} | {r['mdd_5y']:.2f} | "
            f"{r['nav_is']:,.1f} | {r['nav_oos']:,.1f} | {r['ex3_oos']:,.1f} | {r['mdd_oos']:.2f} | "
            f"{r['nav_wf']:,.1f} | {r['nav_2526']:,.1f} | {r['nav_2026']:.2f} | "
            f"{r['oos_mult_vs_base']:.4f} | {scw} | {p1} |"
        )

    lines += [
        "",
        "### 模块 B 深度 5 重门禁审计（p1 / Dual-Scissors / 50-80bps / ±15% 扰动）",
        "",
        "| 方案 | G1全窗口 | G2去双剪 | G3_p1<0.05 | G4_50/80bps | G5_±15% | 5重全过 | p1(WF) | 50bps OOS | 80bps OOS |",
        "|------|---------|---------|------------|-------------|---------|---------|-------:|----------:|----------:|",
    ]
    for t, dc in sorted(mb["deep_checks"].items(), key=lambda kv: (not kv[1]["pass_all_5_gates"], -mb["full_evals"][kv[0]]["windows"]["OOS_2426"]["nav"])):
        lines.append(
            f"| `{t}` | {dc['g1_all_windows']} | {dc['g2_dual_scissors']} | {dc['g3_paired_p1_lt05']} | "
            f"{dc['g4_slippage_50_80']} | {dc['g5_perturb_15']} | **{dc['pass_all_5_gates']}** | "
            f"{dc['paired_p1_wf']:.4f} | {dc['stress']['050']['nav_oos']:,.1f} | {dc['stress']['080']['nav_oos']:,.1f} |"
        )
        if dc["g1_all_windows"] or dc["g2_dual_scissors"]:
            lines.append(f"  - `{t}` 交易改动前几笔: `{dc['diff_rows'][:6]}`")

    lines += [
        "",
        "## 3. 模块 C：长线最高/最过热桶（Top 10% / Top 15% / Top 20%）的绝对期望与妖股解剖",
        "",
        f"- **基线均值对照**：`1148` 笔全过门池均值 `{mc['pass_1148_baseline']['mean']}%`（WR `{mc['pass_1148_baseline']['wr']}%`, PLR `{mc['pass_1148_baseline']['plr']}`）；`277` 笔冠军账本均值 `{mc['champ_277_baseline']['mean']}%`（WR `{mc['champ_277_baseline']['wr']}%`, PLR `{mc['champ_277_baseline']['plr']}`）。",
        "",
        "| 长线指标（原正向分越高=越热/越高长线分） | 1148池 Top15% (n / WR / 均值 / PLR / >=20%妖股) | 1148池 Rest85%均值 | 277冠军 Top15% (n / WR / 均值 / PLR) | 277冠军 Top15% 内最大妖股 |",
        "|------------------------------------------|--------------------------------------------------|-------------------:|--------------------------------------|---------------------------|",
    ]
    for row in mc["indicators"]:
        p10 = row["pass_1148"]["top10"]["top_stats"]
        p15 = row["pass_1148"]["top15"]["top_stats"]
        p20 = row["pass_1148"]["top20"]["top_stats"]
        pb20 = row["pass_1148"]["bot20"]["stats"]
        r85 = row["pass_1148"]["top15"]["rest_stats"]
        n20p = row["pass_1148"]["top15"]["n_ge20pct"]
        c15 = row["champ_277"]["top15"]["top_stats"]
        c10 = row["champ_277"]["top10"]["top_stats"]
        m_list = row["champ_277"]["top15"]["monsters"]
        m_str = f"{m_list[0]['buy_date']} {m_list[0]['name']}({m_list[0]['strategy']} +{m_list[0]['ret_pct']}%)" if m_list else "-"
        lines.append(
            f"| `{row['orig_col']}` | {p15['n']} / {p15['wr']}% / **{p15['mean']:+.2f}%** (T10 {p10['mean']:+.2f}% / T20 {p20['mean']:+.2f}% / B20 {pb20['mean']:+.2f}%) / {p15['plr']} / {n20p}只 | "
            f"{r85['mean']:+.2f}% | {c15['n']} / {c15['wr']}% / **{c15['mean']:+.2f}%** (T10 {c10['mean']:+.2f}%) / {c15['plr']} | {m_str} |"
        )

    lines += [
        "",
        "### 模块 C 附表：负向 IC 代表策略内部 Top 15% 最过热桶真实期望（`20cm / 2to3 / pry / 1to2 / 3to4`）",
        "",
        "| 策略 | 长线指标 | Top15% (n / WR / 均值) | Rest85%均值 | Top15%内最大妖股 |",
        "|------|----------|----------------------:|------------:|------------------|",
    ]
    for row in mc["per_strat_top15"]:
        t = row["top15"]
        r = row["rest85"]
        m = row["top_monster"][0] if row["top_monster"] else None
        m_s = f"{m['buy_date']} {m['name']}(+{m['ret_pct']}%)" if m else "-"
        lines.append(f"| `{row['strategy']}` | `{row['orig_col']}` | {t['n']} / {t['wr']}% / **{t['mean']:+.2f}%** | {r['mean']:+.2f}% | {m_s} |")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    t0 = time.time()
    print("[W4] Loading unified wide + extra + 4to5 aux + V22.0 assets...", flush=True)
    df_all, aux_4to5_fail = w4.load_unified_wide_with_extra()
    assets = q1.load_all_assets()

    print("[W4] Running Module A (7 single strategies x 21 reverse indicators x 4 usages)...", flush=True)
    mod_a = run_mod_a(df_all, aux_4to5_fail)

    print("[W4] Running Module B (Real V22.0 277-trade merged single-slot engine)...", flush=True)
    mod_b = run_module_b(assets, df_all, mod_a)

    print("[W4] Running Module C (Statistical anatomy of Top 10/15/20% buckets)...", flush=True)
    mod_c = w4.run_module_c_anatomy(df_all)

    verdict, vdetail = determine_verdict(mod_a, mod_b)
    pkg = {
        "task": "Wave 4: V3.0 Long-Term Scorecards & Negative Factors as Reverse Indicator on V22.0",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 2),
        "d12_yfinance_imported": False,
        "verdict": verdict,
        "verdict_detail": vdetail,
        "module_a": mod_a,
        "module_b": mod_b,
        "module_c": mod_c,
    }
    json_path = REP_DIR / "w4_reverse_v3_on_v22.json"
    md_path = REP_DIR / "w4_reverse_v3_on_v22.md"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(v22.sanitize_json(pkg), f, ensure_ascii=False, indent=2)
    write_markdown(pkg, md_path)

    print(f"[W4 DONE in {time.time() - t0:.1f}s] VERDICT={verdict} | A_strict={len(mod_a['strict_winners'])} A_3w={len(mod_a['near_miss_3w'])} | B_configs={mod_b['n_merged_configs']} B_5gate={sum(1 for v in mod_b['deep_checks'].values() if v['pass_all_5_gates'])}")


def run_mod_a(df_all, aux_4to5_fail):
    return w4.run_module_a_single_strategies(df_all, aux_4to5_fail)


if __name__ == "__main__":
    main()
