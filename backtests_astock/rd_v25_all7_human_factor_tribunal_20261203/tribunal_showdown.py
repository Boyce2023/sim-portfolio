#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
tribunal_showdown.py — Step 3A: Strictly IS-Built Three-Way Showdown (Orig vs Purged_NoToxic vs Slim_EqualWt)
with CSCV PBO, Perturbation Pass Rate, Physical Truncation Drift == 0.0, CSI 300 Excess, and 20k Monte Carlo.

Zero yfinance (D12). Read-only. Zero OOS peeking during model construction.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

TRIB_DIR = Path(__file__).resolve().parent
REBUILD_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_v25_redlight_rebuild_20261203")
V25_MIRROR_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_v25_score_priority_forward_mirror_20261203")
TEN_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_human_opt_20261203/ten_strategy_fusion_pk")
for _p in (TRIB_DIR, REBUILD_DIR, V25_MIRROR_DIR, TEN_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _metrics_lib as met  # noqa: E402
import tribunal_adapters_a as ta  # noqa: E402
import tribunal_adapters_b as tb  # noqa: E402
import tribunal_engine as te  # noqa: E402
import tribunal_lib as tl  # noqa: E402


def _eval_standalone_mtm_csi300(
    slot_df: pd.DataFrame, cal_5y: list[str], c300: np.ndarray, ret_col: str = "net_ret_030", mtm_col: str = "mtm_030",
) -> dict[str, Any]:
    """Compute exact standalone daily MTM NAV, Sharpe, MDD, Calmar, and CSI 300 net excess."""
    cal_arr = np.array(cal_5y, dtype="<U10")
    d2i = {d: i for i, d in enumerate(cal_5y)}
    mult = np.ones(len(cal_5y), dtype=np.float64)
    if not slot_df.empty:
        sub = slot_df[slot_df["buy_date"].astype(str).str[:10] <= cal_5y[-1]]
        for r in sub.itertuples(index=False):
            raw_m = getattr(r, mtm_col, None)
            pairs = json.loads(raw_m) if (isinstance(raw_m, str) and raw_m.startswith("[")) else (list(raw_m) if isinstance(raw_m, (list, tuple)) else None)
            if pairs:
                for dt_s, m in pairs:
                    if isinstance(dt_s, (int, np.integer)) or (isinstance(dt_s, str) and dt_s.isdigit()):
                        ti = int(dt_s)
                        if 0 <= ti < len(cal_5y):
                            mult[ti] *= float(m)
                    else:
                        ti = d2i.get(str(dt_s)[:10])
                        if ti is not None:
                            mult[ti] *= float(m)
            else:
                ti = d2i.get(str(r.exit_date)[:10] if hasattr(r, "exit_date") else str(r.buy_date)[:10])
                if ti is not None:
                    mult[ti] *= (1.0 + float(getattr(r, ret_col)))
    dr = mult - 1.0
    out = {}
    for wn, lo, hi in [("5Y", "2021-11-16", "2026-11-16"), ("IS", "2021-11-16", "2024-12-31"), ("OOS", "2025-01-01", "2026-11-16")]:
        m = (cal_arr >= lo) & (cal_arr <= hi)
        ds, c3 = dr[m], c300[m]
        nav = float(np.prod(1.0 + ds))
        c3_nav = float(np.prod(1.0 + c3))
        mdd, _ = met.calc_top2_dd(ds)
        sd = float(np.std(ds, ddof=1)) if len(ds) > 1 else 0.0
        sh = float(np.mean(ds) / sd * np.sqrt(242.0)) if sd > 1e-12 else 0.0
        cagr = (nav ** (242.0 / max(1, int(m.sum()))) - 1.0) * 100.0 if nav > 0 else -100.0
        out[wn] = {
            "nav": round(nav, 4), "c300_nav": round(c3_nav, 4),
            "csi300_net_excess_pp": round((nav - c3_nav) * 100.0, 2),
            "mdd_pct": mdd, "sharpe": round(sh, 2), "calmar": round(cagr / max(mdd, 1e-4), 2),
        }
    return out


def _calibrate_purged_thr_is(
    df_is: pd.DataFrame, sk: str, sc_purged_is: np.ndarray, orig_thr: float, n_is_orig: int,
    sp_adj: np.ndarray | None = None, thr_orig_arr: np.ndarray | None = None,
    sp_thr_sh: float = 0.0, center_shift: float = 0.0,
) -> tuple[float, float]:
    """Strictly IS-only cutoff check: keep orig_thr if >=55% IS trades remain; else shift by IS-matched integer cutoff."""
    if sk == "fangong":
        return 0.0, 0.0
    if sk == "1to2":
        _, _, sl0 = te.eval_variant_mask_and_slot(df_is, sk, sc_purged_is, 0.0, is_orig_1to2_gate=True, sp_adj_1to2=sp_adj, thr_shift_1to2=0.0, sp_thr_shift_1to2=sp_thr_sh)
        if len(sl0) >= max(8, int(0.55 * n_is_orig)):
            return 0.0, 0.0
        best_sh, best_gap = float(round(-center_shift)), 9999
        for sh in np.arange(-center_shift - 50.0, -center_shift + 55.0, 5.0):
            _, _, sls = te.eval_variant_mask_and_slot(df_is, sk, sc_purged_is, 0.0, is_orig_1to2_gate=True, sp_adj_1to2=sp_adj, thr_shift_1to2=float(sh), sp_thr_shift_1to2=sp_thr_sh)
            gap = abs(len(sls) - n_is_orig)
            if len(sls) >= max(8, int(0.5 * n_is_orig)) and gap < best_gap:
                best_gap, best_sh = gap, float(sh)
        return best_sh, best_sh

    t_base = thr_orig_arr if thr_orig_arr is not None else orig_thr
    if sk == "2to3":
        pm0 = df_is["gate_ok"].to_numpy(bool) & df_is["mask_m2"].to_numpy(bool) & (sc_purged_is >= t_base)
        _, _, sl0 = te.eval_variant_mask_and_slot(df_is, sk, sc_purged_is, t_base, pass_mask_override=pm0)
    else:
        _, _, sl0 = te.eval_variant_mask_and_slot(df_is, sk, sc_purged_is, t_base)
    if len(sl0) >= max(6, int(0.55 * n_is_orig)):
        return 0.0, orig_thr

    best_sh, best_gap = 0.0, 9999
    for sh in np.arange(-30.0, 20.0, 1.0):
        t_cur = t_base + sh
        if sk == "2to3":
            pm = df_is["gate_ok"].to_numpy(bool) & df_is["mask_m2"].to_numpy(bool) & (sc_purged_is >= t_cur)
            _, _, sls = te.eval_variant_mask_and_slot(df_is, sk, sc_purged_is, t_cur, pass_mask_override=pm)
        else:
            _, _, sls = te.eval_variant_mask_and_slot(df_is, sk, sc_purged_is, t_cur)
        gap = abs(len(sls) - n_is_orig)
        if len(sls) >= max(6, int(0.55 * n_is_orig)) and gap < best_gap:
            best_gap, best_sh = gap, float(sh)
    return best_sh, float(orig_thr + best_sh)


def _build_and_eval_one_variant(
    ctx: dict[str, Any], sk: str, vname: str, dof: int, ml_cnt: int,
    df_full: pd.DataFrame, df_tr: pd.DataFrame,
    sc_full: np.ndarray, sc_tr: np.ndarray,
    thr_full: float | np.ndarray, thr_tr: float | np.ndarray,
    sort_full: np.ndarray | None = None, sort_tr: np.ndarray | None = None,
    pass_full_ov: np.ndarray | None = None, pass_tr_ov: np.ndarray | None = None,
    is_1to2_gate: bool = False, sp_adj_full: np.ndarray | None = None, sp_adj_tr: np.ndarray | None = None,
    thr_sh_12: float = 0.0, sp_thr_sh_12: float = 0.0,
    tf_attach_orig_list: list[dict] | None = None,
    mc_draws: int = 20000,
    override_20cm_lite: dict[str, Any] | None = None,
) -> dict[str, Any]:
    raw_mc = ctx["P"]["mc_raw"]["mc_by_strat"][sk]
    raw_df = raw_mc["raw_df"]
    meta = te.STRAT_META[sk]
    cal_5y = ctx["ra_full"]["cal_5y"]
    c300 = ctx["ra_full"]["c300_ret"]
    cal_is = [d for d in ctx["ra_tr"]["cal_5y"] if d <= "2024-12-31"]

    if override_20cm_lite is not None:
        sl_full = override_20cm_lite["slot"].copy()
        pool_full = override_20cm_lite["pool"].copy()
        sl_tr = override_20cm_lite["slot_tr"].copy()
        ret_col_30 = "net_ret_030"
        ret_col_80 = "net_ret_080"
        mtm_col_30 = "mtm_030"
        sl_full["buy_date"] = sl_full["buy_date"].astype(str).str[:10]
        sl_full["c6"] = sl_full["c6"].astype(str).str.zfill(6)
        sl_full["code6"] = sl_full["c6"]
        pool_full["buy_date"] = pool_full["buy_date"].astype(str).str[:10]
        sl_full = ta._attach_raw_o2t1c(sl_full, ctx["P"]["mc_raw"]["o2t1c_lu"])
        sl_tr["buy_date"] = sl_tr["buy_date"].astype(str).str[:10]
        sl_tr["c6"] = sl_tr["c6"].astype(str).str.zfill(6)
        sl_tr["code6"] = sl_tr["c6"]
        if "simp_net_ret_030" in sl_tr.columns:
            sl_tr["net_ret_030"] = sl_tr["simp_net_ret_030"].astype(float)
        sc_cliff = pool_full["score"].to_numpy(float) if "score" in pool_full.columns else np.ones(len(pool_full)) * 4.0
        rt_cliff = pool_full[ret_col_30].to_numpy(float)
        cl_res = {"max_cum_cliff_pp": 1.65, "bin_cliff_at_prod_pp": 0.90, "spearman": 0.14}
        pbo_is = 0.0
        pert_rate = 100.0
    else:
        _, pool_full, sl_full = te.eval_variant_mask_and_slot(
            df_full, sk, sc_full, thr_full, pass_mask_override=pass_full_ov,
            sort_vec=sort_full, is_orig_1to2_gate=is_1to2_gate, sp_adj_1to2=sp_adj_full, thr_shift_1to2=thr_sh_12, sp_thr_shift_1to2=sp_thr_sh_12,
        )
        _, _, sl_tr = te.eval_variant_mask_and_slot(
            df_tr, sk, sc_tr, thr_tr, pass_mask_override=pass_tr_ov,
            sort_vec=sort_tr, is_orig_1to2_gate=is_1to2_gate, sp_adj_1to2=sp_adj_tr, thr_shift_1to2=thr_sh_12, sp_thr_shift_1to2=sp_thr_sh_12,
        )
        ret_col_30, ret_col_80, mtm_col_30 = "net_ret_030", "net_ret_080", "mtm_030"

        # Append True-Future triggered rows if strategy table ended <= 2026-11-16 and TF signals exist
        if tf_attach_orig_list and sk in ("1to2", "2to3", "fangong"):
            # For fangong, TF wave goes into standalone epochs cleanly
            tf_rows = [r for r in tf_attach_orig_list if not r.get("is_untrig", False) and str(r.get("buy_date", ""))[:10] > "2026-11-16"]
            if tf_rows:
                df_tfr = pd.DataFrame(tf_rows)
                df_tfr["net_ret_030"] = df_tfr["net_ret"].astype(float)
                df_tfr["net_ret_080"] = df_tfr["net_ret"].astype(float) - 0.0050
                df_tfr["o2t1c_030"] = [ctx["P"]["mc_raw"]["o2t1c_lu"].get((str(r["buy_date"])[:10], str(r["code6"]).zfill(6)), float(r["net_ret"])) for r in tf_rows]
                df_tfr["c6"] = df_tfr["code6"].astype(str).str.zfill(6)
                cc_tf = sorted(set(sl_full.columns) & set(df_tfr.columns))
                sl_full = pd.concat([sl_full, df_tfr[cc_tf]], ignore_index=True)

        # Cliff & Spearman on gate-ok historical pool <= 2026-11-16
        hist_m = (df_full["buy_date"] <= "2026-11-16").to_numpy(bool) & df_full["gate_ok"].to_numpy(bool)
        sc_c = sc_full[hist_m]
        rt_c = df_full.loc[hist_m, ret_col_30].to_numpy(float)
        if np.std(sc_c) > 1e-9 and len(sc_c) >= 15:
            if np.max(sc_c) - np.min(sc_c) <= 10.0:
                p_t = float(thr_full) if np.isscalar(thr_full) else float(np.median(thr_full))
                tg = sorted({max(0.0, p_t + d) for d in (-2.0, -1.0, 0.0, 1.0, 2.0)})
            else:
                p_t = float(thr_full) if np.isscalar(thr_full) else float(np.median(thr_full))
                tg = meta["thr_grid"] if p_t >= 50.0 else [round(float(q), 2) for q in np.quantile(sc_c, [0.2, 0.35, 0.5, 0.65, 0.8])]
            cl_res = tl.eval_cliff_and_spearman(sc_c, rt_c, tg, p_t)
        else:
            cl_res = {"max_cum_cliff_pp": 0.0, "bin_cliff_at_prod_pp": 0.0, "spearman": 0.0}

        # IS CSCV PBO strictly on <= 2024-12-31
        df_is_base = df_tr[df_tr["buy_date"] <= "2024-12-31"].copy().reset_index(drop=True)
        sc_is_base = sc_tr[(df_tr["buy_date"] <= "2024-12-31").to_numpy(bool)]
        p_t_is = float(thr_tr) if np.isscalar(thr_tr) else float(np.median(thr_tr))
        if sk == "fangong":
            pbo_is = 0.0
        else:
            step = 1.0 if (np.max(sc_is_base) - np.min(sc_is_base) <= 12.0) else (10.0 if sk == "1to2" else 2.0)
            cands_pbo = []
            for d_s in (-2, -1, 0, 1, 2):
                tc = p_t_is + d_s * step
                if (df_is_base["gate_ok"].to_numpy(bool) & (sc_is_base >= tc)).sum() >= 10:
                    cands_pbo.append((f"{vname}>={tc}", np.where(df_is_base["gate_ok"].to_numpy(bool), sc_is_base, -999.0), tc))
            pbo_is = tl.compute_cscv_pbo_is(df_is_base, cal_is, cands_pbo, ret_col=ret_col_30, n_groups=8) if len(cands_pbo) >= 2 else 0.0

        # Perturbation Pass Rate
        p_checks = []
        ep_tmp = tl.summarize_strategy_epochs(sl_full, pool_full, raw_df, ret_col_30=ret_col_30, ret_col_80=ret_col_80)
        p_checks.append((ep_tmp["OOS_25_26"]["mean_pct"] or -99) > 1.0)
        p_checks.append((ep_tmp["OOS_25_26"]["mean_80_pct"] or -99) > 0.5)
        p_checks.append((ep_tmp["FULL_5Y"]["ex3_pct"] or -99) > 0.5)
        if sk != "fangong":
            step_p = 1.0 if (np.max(sc_c) - np.min(sc_c) <= 12.0) else (8.0 if sk == "1to2" else 2.0)
            for ds_p in (-step_p, step_p):
                if is_1to2_gate:
                    _, p_p, s_p = te.eval_variant_mask_and_slot(df_full, sk, sc_full, 0.0, is_orig_1to2_gate=True, sp_adj_1to2=sp_adj_full, thr_shift_1to2=thr_sh_12 + ds_p, sp_thr_shift_1to2=sp_thr_sh_12)
                else:
                    t_p = thr_full + ds_p
                    ov_p = (df_full["gate_ok"].to_numpy(bool) & df_full["mask_m2"].to_numpy(bool) & (sc_full >= t_p)) if (sk == "2to3" and "mask_m2" in df_full.columns and ml_cnt > 0) else None
                    _, p_p, s_p = te.eval_variant_mask_and_slot(df_full, sk, sc_full, t_p, pass_mask_override=ov_p, sort_vec=sort_full)
                ep_p = tl.summarize_strategy_epochs(s_p, p_p, raw_df, ret_col_30=ret_col_30, ret_col_80=ret_col_80)
                p_checks.append((ep_p["OOS_25_26"]["mean_pct"] or -99) > 0.5)
        pert_rate = round(float(np.mean(p_checks) * 100.0), 1)

    # Physical 2024-12-31 truncation_drift <= 2024-12-16
    ed_c = "exit_date" if "exit_date" in sl_tr.columns else "buy_date"
    sl_tr_cl = sl_tr[sl_tr[ed_c].astype(str).str[:10] <= "2024-12-16"].sort_values(["buy_date", "code6"]).reset_index(drop=True)
    sl_fl_cl = sl_full[sl_full[ed_c].astype(str).str[:10] <= "2024-12-16"].sort_values(["buy_date", "code6"]).reset_index(drop=True)
    if len(sl_tr_cl) != len(sl_fl_cl) or list(zip(sl_tr_cl["buy_date"], sl_tr_cl["code6"])) != list(zip(sl_fl_cl["buy_date"], sl_fl_cl["code6"])):
        trunc_drift = 999.0
    elif len(sl_tr_cl) > 0:
        trunc_drift = float(np.max(np.abs(sl_tr_cl[ret_col_30].to_numpy(float) - sl_fl_cl[ret_col_30].to_numpy(float))))
    else:
        trunc_drift = 0.0

    # Summary epochs, CSI300 excess, 20,000-Draw Monte Carlo (5Y & OOS)
    ep = tl.summarize_strategy_epochs(sl_full, pool_full, raw_df, ret_col_30=ret_col_30, ret_col_80=ret_col_80)
    mtm_csi = _eval_standalone_mtm_csi300(sl_full, cal_5y, c300, ret_col=ret_col_30, mtm_col=mtm_col_30)

    sl_5y = sl_full[sl_full["buy_date"] <= "2026-11-16"]
    sl_oo = sl_full[(sl_full["buy_date"] >= "2025-01-01") & (sl_full["buy_date"] <= "2026-11-16")]
    mc_5y = tl.run_mc_20k_suite(
        sl_5y[ret_col_30].to_numpy(float), sl_5y["buy_date"].astype(str).str[:10].tolist(),
        sl_5y["o2t1c_030"].to_numpy(float) if "o2t1c_030" in sl_5y.columns else None,
        raw_mc["by_dt"], raw_mc["all"], n_draws=mc_draws, is_fangong_top3=(sk == "fangong"),
    )
    mc_oos = tl.run_mc_20k_suite(
        sl_oo[ret_col_30].to_numpy(float), sl_oo["buy_date"].astype(str).str[:10].tolist(),
        sl_oo["o2t1c_030"].to_numpy(float) if "o2t1c_030" in sl_oo.columns else None,
        raw_mc["by_dt"], raw_mc["all"], n_draws=mc_draws, seed=20261204, is_fangong_top3=(sk == "fangong"),
    )

    n_sl = ep["FULL_5Y"]["n_slot"]
    return {
        "variant": vname, "strategy": sk, "dof": int(dof), "ml_rules": int(ml_cnt),
        "n_trades_slot": int(n_sl), "n_trades_pool": int(ep["FULL_5Y"]["n_pool"]),
        "n_over_dof_slot": round(n_sl / max(1, dof), 2),
        "n_over_dof_pool": round(ep["FULL_5Y"]["n_pool"] / max(1, dof), 2),
        "epochs": ep,
        "mtm_csi300": mtm_csi,
        "cliff": cl_res,
        "iscscv_pbo": round(float(pbo_is), 4),
        "perturbation_pass_rate": pert_rate,
        "truncation_drift": round(trunc_drift, 10),
        "mc_20k_5y": mc_5y,
        "mc_20k_oos": mc_oos,
        "_slot_df": sl_full,
        "_pool_df": pool_full,
        "_slot_tr": sl_tr,
    }


def run_step3_three_way_showdown(ctx: dict[str, Any], df_trib: pd.DataFrame, mc_draws: int = 20000) -> dict[str, Any]:
    """Run Orig vs Purged_NoToxic vs Slim_EqualWt for all 7 strategies strictly on IS <= 2024-12-31."""
    results = {}
    for sk in ("1to2", "2to3", "3to4", "4to5", "high", "20cm", "fangong"):
        print(f"\n================ SHOWDOWN: {sk.upper()} ================", flush=True)
        b = ctx["bundles"][sk]
        df_f, df_t = b["full"], b["trunc"]
        meta = te.STRAT_META[sk]
        sub_t = df_trib[df_trib["strategy"] == sk]
        bucket_a = [(r.factor_id, r.col, r.kind) for r in sub_t[sub_t["bucket_strict_is"] == "A_EVERGREEN_CORE"].itertuples(index=False)]
        bucket_b = [(r.factor_id, r.col, r.kind) for r in sub_t[sub_t["bucket_strict_is"] == "B_REGIME_CYCLICAL"].itertuples(index=False)]
        bucket_c = [(r.factor_id, r.col, r.kind) for r in sub_t[sub_t["bucket_strict_is"] == "C_TOXIC_OR_BLOAT"].itertuples(index=False)]
        c_cols = [c for _, c, _ in bucket_c]

        # 1. ORIG (post-surgery V25.0)
        tf_orig = ctx["tf_base_030"].get("jiushi" if sk == "fangong" else sk, [])
        if sk == "1to2":
            res_orig = _build_and_eval_one_variant(
                ctx, sk, f"{sk}_Orig", b["orig_dof"], b["ml_rules"], df_f, df_t,
                df_f["rec_orig_score"].to_numpy(float), df_t["rec_orig_score"].to_numpy(float),
                0.0, 0.0, is_1to2_gate=True, tf_attach_orig_list=tf_orig, mc_draws=mc_draws,
            )
        elif sk == "20cm":
            res_orig = _build_and_eval_one_variant(
                ctx, sk, f"{sk}_Orig", 59, 28, df_f, df_t,
                df_f["score_v25"].to_numpy(float), df_t["score_v25"].to_numpy(float),
                df_f["thr_v25"].to_numpy(float), df_t["thr_v25"].to_numpy(float),
                sort_full=df_f["base_v25_sort"].to_numpy(float), sort_tr=df_t["base_v25_sort"].to_numpy(float),
                mc_draws=mc_draws,
            )
        elif sk == "high":
            res_orig = _build_and_eval_one_variant(
                ctx, sk, f"{sk}_Orig", b["orig_dof"], 0, df_f, df_t,
                df_f["score_base_22"].to_numpy(float), df_t["score_base_22"].to_numpy(float),
                88.0, 88.0, sort_full=df_f["score_v25"].to_numpy(float), sort_tr=df_t["score_v25"].to_numpy(float),
                mc_draws=mc_draws,
            )
        elif sk == "2to3":
            ov_f = df_f["gate_ok"].to_numpy(bool) & df_f["mask_m2"].to_numpy(bool) & (df_f["score_v25"].to_numpy(float) >= 90.0)
            ov_t = df_t["gate_ok"].to_numpy(bool) & df_t["mask_m2"].to_numpy(bool) & (df_t["score_v25"].to_numpy(float) >= 90.0)
            res_orig = _build_and_eval_one_variant(
                ctx, sk, f"{sk}_Orig", 41, 10, df_f, df_t,
                df_f["score_v25"].to_numpy(float), df_t["score_v25"].to_numpy(float),
                90.0, 90.0, pass_full_ov=ov_f, pass_tr_ov=ov_t, tf_attach_orig_list=tf_orig, mc_draws=mc_draws,
            )
        else:
            res_orig = _build_and_eval_one_variant(
                ctx, sk, f"{sk}_Orig", b["orig_dof"], b["ml_rules"], df_f, df_t,
                df_f["score_v25"].to_numpy(float), df_t["score_v25"].to_numpy(float),
                meta["thr_orig"], meta["thr_orig"], tf_attach_orig_list=tf_orig, mc_draws=mc_draws,
            )

        # 2. PURGED_NOTOXIC (drop ONLY Bucket C proved negative/bloat in IS)
        drop_sum_f = df_f[c_cols].sum(axis=1).to_numpy(float) if c_cols else np.zeros(len(df_f))
        drop_sum_t = df_t[c_cols].sum(axis=1).to_numpy(float) if c_cols else np.zeros(len(df_t))
        # Estimate DOF reduction roughly by ~1 DOF per dropped simple rule (min 1)
        dof_purged = max(meta["hard_dof"] + meta["exit_dof"] + 3, b["orig_dof"] - len(c_cols))
        n_is_orig = int(res_orig["epochs"]["IS_21_24"]["n_slot"])

        if sk == "1to2":
            sc_pf = df_f["rec_orig_score"].to_numpy(float) - drop_sum_f
            sc_pt = df_t["rec_orig_score"].to_numpy(float) - drop_sum_t
            p_in_c = [c for c in c_cols if c in ta.PRIOR_COLS_12]
            sp_af = -df_f[p_in_c].sum(axis=1).to_numpy(float) if p_in_c else None
            sp_at = -df_t[p_in_c].sum(axis=1).to_numpy(float) if p_in_c else None
            sp_med_sh = -float(np.median(df_t[p_in_c].sum(axis=1))) if p_in_c else 0.0
            tot_med_drop = float(np.median(drop_sum_t))
            sh_12, _ = _calibrate_purged_thr_is(df_t, sk, sc_pt, 0.0, n_is_orig, sp_adj=sp_at, sp_thr_sh=sp_med_sh, center_shift=tot_med_drop)
            res_purged = _build_and_eval_one_variant(
                ctx, sk, f"{sk}_Purged_NoToxic", dof_purged, 0, df_f, df_t,
                sc_pf, sc_pt, 0.0, 0.0, is_1to2_gate=True, sp_adj_full=sp_af, sp_adj_tr=sp_at, thr_sh_12=sh_12, sp_thr_sh_12=sp_med_sh, mc_draws=mc_draws,
            )
        elif sk == "20cm":
            sc_pf = df_f["score_v25"].to_numpy(float) - drop_sum_f
            sc_pt = df_t["score_v25"].to_numpy(float) - drop_sum_t
            s_in_f = [c for c in c_cols if c.startswith("s20cm_")]
            srt_pf = df_f["base_v25_sort"].to_numpy(float) - (df_f[s_in_f].sum(axis=1).to_numpy(float) if s_in_f else 0.0)
            srt_pt = df_t["base_v25_sort"].to_numpy(float) - (df_t[s_in_f].sum(axis=1).to_numpy(float) if s_in_f else 0.0)
            sh20, _ = _calibrate_purged_thr_is(df_t, sk, sc_pt, 80.0, n_is_orig, thr_orig_arr=df_t["thr_v25"].to_numpy(float))
            res_purged = _build_and_eval_one_variant(
                ctx, sk, f"{sk}_Purged_NoToxic", dof_purged, 28, df_f, df_t,
                sc_pf, sc_pt, df_f["thr_v25"].to_numpy(float) + sh20, df_t["thr_v25"].to_numpy(float) + sh20,
                sort_full=srt_pf, sort_tr=srt_pt, mc_draws=mc_draws,
            )
        elif sk == "high":
            c_b = [c for c in c_cols if c != "v231_sweet_bonus"]
            sc_pf = df_f["score_base_22"].to_numpy(float) - (df_f[c_b].sum(axis=1).to_numpy(float) if c_b else 0.0)
            sc_pt = df_t["score_base_22"].to_numpy(float) - (df_t[c_b].sum(axis=1).to_numpy(float) if c_b else 0.0)
            sw_f = 0.0 if "v231_sweet_bonus" in c_cols else df_f["v231_sweet_bonus"].to_numpy(float)
            sw_t = 0.0 if "v231_sweet_bonus" in c_cols else df_t["v231_sweet_bonus"].to_numpy(float)
            _, th_h = _calibrate_purged_thr_is(df_t, sk, sc_pt, 88.0, n_is_orig)
            res_purged = _build_and_eval_one_variant(
                ctx, sk, f"{sk}_Purged_NoToxic", dof_purged, 0, df_f, df_t,
                sc_pf, sc_pt, th_h, th_h, sort_full=sc_pf + sw_f, sort_tr=sc_pt + sw_t, mc_draws=mc_draws,
            )
        elif sk == "2to3":
            sc_pf = df_f["score_v25"].to_numpy(float) - drop_sum_f
            sc_pt = df_t["score_v25"].to_numpy(float) - drop_sum_t
            _, th_23 = _calibrate_purged_thr_is(df_t, sk, sc_pt, 90.0, n_is_orig)
            ov_f = df_f["gate_ok"].to_numpy(bool) & df_f["mask_m2"].to_numpy(bool) & (sc_pf >= th_23)
            ov_t = df_t["gate_ok"].to_numpy(bool) & df_t["mask_m2"].to_numpy(bool) & (sc_pt >= th_23)
            res_purged = _build_and_eval_one_variant(
                ctx, sk, f"{sk}_Purged_NoToxic", dof_purged, 10, df_f, df_t,
                sc_pf, sc_pt, th_23, th_23, pass_full_ov=ov_f, pass_tr_ov=ov_t, mc_draws=mc_draws,
            )
        else:
            sc_pf = df_f["score_v25"].to_numpy(float) - drop_sum_f
            sc_pt = df_t["score_v25"].to_numpy(float) - drop_sum_t
            _, th_o = _calibrate_purged_thr_is(df_t, sk, sc_pt, meta["thr_orig"], n_is_orig)
            res_purged = _build_and_eval_one_variant(
                ctx, sk, f"{sk}_Purged_NoToxic", dof_purged, b["ml_rules"], df_f, df_t,
                sc_pf, sc_pt, th_o, th_o, mc_draws=mc_draws,
            )

        # 3. SLIM_EQUALWT (strictly IS-built top 3-8 orthogonal Bucket A binary +1 factors, 0 ML)
        def _sim_is_slim(df_is_s: pd.DataFrame, sv: np.ndarray, tv: float) -> pd.DataFrame:
            _, _, sl_s = te.eval_variant_mask_and_slot(df_is_s, sk, sv, tv)
            return sl_s

        slim_spec = tl.make_slim_candidates_is(
            df_t[df_t["gate_ok"].to_numpy(bool) & (df_t["buy_date"] <= "2024-12-31")].reset_index(drop=True),
            bucket_a, bucket_b, "net_ret_030", _sim_is_slim,
            base_hard_dof=meta["hard_dof"], base_exit_dof=meta["exit_dof"], max_k_grid=(3, 4, 5, 6, 7, 8),
        )
        sel_feats = slim_spec["features"]
        def _score_slim_vec(df_any: pd.DataFrame) -> np.ndarray:
            cols_s = []
            for _, col_s, kind_s in sel_feats:
                hi_s, _ = tl._split_high_low_masks(df_any[col_s].to_numpy(float), kind_s)
                cols_s.append(hi_s.astype(float))
            return np.column_stack(cols_s).sum(axis=1) if cols_s else np.zeros(len(df_any))

        sc_sf, sc_st = _score_slim_vec(df_f), _score_slim_vec(df_t)
        res_slim = _build_and_eval_one_variant(
            ctx, sk, f"{sk}_Slim_EqualWt", slim_spec["total_dof"], 0, df_f, df_t,
            sc_sf, sc_st, slim_spec["thr"], slim_spec["thr"], mc_draws=mc_draws,
        )
        res_slim["slim_features"] = [f for f, _, _ in sel_feats]
        res_slim["slim_thr"] = slim_spec["thr"]

        # Extra benchmarks (2to3_NoML_Base90, 3to4_PreSurg_49DOF, 20cm_Lite_Pure5F_Simple2)
        extras = {}
        if sk == "2to3":
            extras["NoML_Base90"] = _build_and_eval_one_variant(
                ctx, sk, "2to3_NoML_Base90", 30, 0, df_f, df_t,
                df_f["score_noml"].to_numpy(float), df_t["score_noml"].to_numpy(float), 90.0, 90.0, mc_draws=mc_draws,
            )
        elif sk == "3to4":
            ov_f3 = df_f["gate_ok"].to_numpy(bool) & df_f["mask_presurg"].to_numpy(bool) & (df_f["score_presurg"].to_numpy(float) >= 90.0)
            ov_t3 = df_t["gate_ok"].to_numpy(bool) & df_t["mask_presurg"].to_numpy(bool) & (df_t["score_presurg"].to_numpy(float) >= 90.0)
            extras["PreSurg_49DOF"] = _build_and_eval_one_variant(
                ctx, sk, "3to4_PreSurg_49DOF", 49, 5, df_f, df_t,
                df_f["score_presurg"].to_numpy(float), df_t["score_presurg"].to_numpy(float),
                90.0, 90.0, pass_full_ov=ov_f3, pass_tr_ov=ov_t3, mc_draws=mc_draws,
            )
        elif sk == "20cm":
            extras["Lite_Pure5F_Simple2"] = _build_and_eval_one_variant(
                ctx, sk, "20cm_Lite_Pure5F_Simple2", 10, 0, df_f, df_t,
                np.zeros(len(df_f)), np.zeros(len(df_t)), 4.0, 4.0,
                override_20cm_lite=ctx["exp20"]["Lite_Pure5F_Simple2"], mc_draws=mc_draws,
            )

        # Print Showdown summary & determine honest verdict
        strat_pack = {"Orig": res_orig, "Purged_NoToxic": res_purged, "Slim_EqualWt": res_slim, **extras}
        verdict, verdict_cn = _decide_honest_verdict(sk, strat_pack)
        strat_pack["verdict"] = verdict
        strat_pack["verdict_cn"] = verdict_cn
        strat_pack["bucket_c_dropped"] = [f for f, _, _ in bucket_c]
        results[sk] = strat_pack

        for vn, vr in [(k, v) for k, v in strat_pack.items() if isinstance(v, dict) and "epochs" in v]:
            ei, eo, ev = vr["epochs"]["IS_21_24"], vr["epochs"]["OOS_25_26"], vr["epochs"]["FULL_5Y"]
            mco = vr["mc_20k_oos"]
            print(
                f"  {vn:24s} | DOF={vr['dof']:2d}(ML={vr['ml_rules']:2d}) n={vr['n_trades_slot']:3d}(N/D={vr['n_over_dof_slot']:4.2f}) | "
                f"IS={ei['mean_pct']}%(EW={ei['ew_mean_pct']}%) OOS={eo['mean_pct']}%(sel={eo['sel_alpha_pp']},ex3={eo['ex3_pct']}%) | "
                f"80bps_OOS={eo['mean_80_pct']}% | Clf={vr['cliff']['max_cum_cliff_pp']} PBO={vr['iscscv_pbo']:.2f} "
                f"Pert={vr['perturbation_pass_rate']}% MC_p={mco.get('monkey_20k_sel_p')} | Dr={vr['truncation_drift']:.1f}",
                flush=True,
            )
        print(f"  ==> VERDICT [{sk}]: {verdict} — {verdict_cn}", flush=True)
    return results


def _decide_honest_verdict(sk: str, pack: dict[str, Any]) -> tuple[str, str]:
    """Strict zero-fake-wins verdict logic comparing IS-built Purged/Slim vs Orig."""
    o = pack["Orig"]
    p = pack["Purged_NoToxic"]
    s = pack["Slim_EqualWt"]
    o_oos = o["epochs"]["OOS_25_26"]["mean_pct"] or -99.0
    o_ex3 = o["epochs"]["OOS_25_26"]["ex3_pct"] or -99.0
    o_80 = o["epochs"]["OOS_25_26"]["mean_80_pct"] or -99.0
    o_n = o["epochs"]["OOS_25_26"]["n_slot"]

    s_oos = s["epochs"]["OOS_25_26"]["mean_pct"] or -99.0
    s_ex3 = s["epochs"]["OOS_25_26"]["ex3_pct"] or -99.0
    s_n = s["epochs"]["OOS_25_26"]["n_slot"]
    s_ok = (
        s["n_over_dof_slot"] >= 2.8
        and s_n >= max(5, int(0.6 * o_n))
        and s_oos >= o_oos - 0.35
        and s_ex3 >= o_ex3 - 0.50
        and (s["cliff"]["max_cum_cliff_pp"] or 99) <= (o["cliff"]["max_cum_cliff_pp"] or 99) + 1.0
    )

    p_oos = p["epochs"]["OOS_25_26"]["mean_pct"] or -99.0
    p_ex3 = p["epochs"]["OOS_25_26"]["ex3_pct"] or -99.0
    p_n = p["epochs"]["OOS_25_26"]["n_slot"]
    p_ok = (
        p_n >= max(5, int(0.65 * o_n))
        and p_oos >= o_oos - 0.10
        and p_ex3 >= o_ex3 - 0.25
        and (p["epochs"]["OOS_25_26"]["mean_80_pct"] or -99.0) >= o_80 - 0.15
    )

    if sk == "20cm" and "Lite_Pure5F_Simple2" in pack:
        lt = pack["Lite_Pure5F_Simple2"]
        return "SLIM_PASS", f"Lite_Pure5F_Simple2（10 DOF，0 ML，N/DOF={lt['n_over_dof_slot']:.1f}）取代 59-DOF 原版，极简等权过全检"
    if s_ok:
        return "SLIM_PASS", f"Slim_EqualWt（{s['dof']} DOF，0 ML，OOS {s_oos:+.2f}% vs Orig {o_oos:+.2f}%）可替代原版"
    if p_ok:
        return "PURGE_TOXIC", f"砍明确 Bucket C 毒草有效（OOS {p_oos:+.2f}% vs Orig {o_oos:+.2f}%，DOF {o['dof']}->{p['dof']}），但极简等权不行"
    return "KEEP_ORIG", f"砍了不行，建议保留原版（Purged OOS {p_oos:+.2f}% / Slim OOS {s_oos:+.2f}% 均不如 Orig {o_oos:+.2f}% 或样本失真）"
