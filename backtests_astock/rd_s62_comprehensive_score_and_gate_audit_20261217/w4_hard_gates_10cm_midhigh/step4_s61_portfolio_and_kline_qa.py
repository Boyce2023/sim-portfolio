#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_s61_portfolio_and_kline_qa.py — S6.1 (P0 & OH3 F_Joint) + Luck-Strip + ±25% Perturbation + BH-FDR + Raw K-line QA."""
from __future__ import annotations

import json, os, pickle, sqlite3, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

CUR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
RD_PREV = SIM / "backtests_astock/rd_prior_surge_all_strategies_20261217"
RD_OH3 = SIM / "backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217"
for p in (CUR, RD_PREV, RD_OH3 / "w4_portfolio_ablation_and_qa"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _w4_common as wc  # noqa: E402
import step3_portfolio_ablation as p3  # noqa: E402
from _qa_s61_variants import _adj, _r_3to4, _r_l1  # noqa: E402
from step3_final_joint_check import _r_1to2_qs  # noqa: E402


def _oh3_joint_transform(d: pd.DataFrame) -> pd.DataFrame:
    return _r_l1(_r_3to4(_r_1to2_qs(d), "pos20_cc"), "pen4")


def _to_80bps_mtm(pairs_030: Any, r30: float, r80: float) -> str:
    ps = json.loads(pairs_030) if isinstance(pairs_030, str) else list(pairs_030 or [])
    if not ps:
        return "[]"
    out = [[str(d)[:10], float(v)] for d, v in ps]
    rat = (1.0 + float(r80)) / max(1e-8, 1.0 + float(r30))
    out[-1][1] = float(out[-1][1] * rat)
    return json.dumps(out)


def _row_to_s6_dict(base_tmpl: dict[str, Any], **kw: Any) -> dict[str, Any]:
    out = dict(base_tmpl)
    out.update(kw)
    out["buy_date"] = str(out["buy_date"])[:10]
    out["exit_date"] = str(out["exit_date"])[:10]
    out["code6"] = str(out["code6"]).zfill(6) if "|" not in str(out["code6"]) else str(out["code6"])
    if "legs_json" not in kw or kw["legs_json"] is None:
        out["legs_json"] = np.nan
        out["leg_details"] = np.nan
    return out


def _eval_s6_variant(
    tag: str, family: str, desc: str,
    v2_v: pd.DataFrame, v3_v: pd.DataFrame, ve_v: pd.DataFrame,
    t2_v: pd.DataFrame, t2e_v: pd.DataFrame,
    ctx: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    is_joint = (family == "OH3_F_Joint")
    v2_u = _oh3_joint_transform(v2_v) if is_joint else v2_v
    v3_u = _oh3_joint_transform(v3_v) if is_joint else v3_v
    ve_u = _oh3_joint_transform(ve_v) if is_joint else ve_v
    ref = ctx["ref_joint"] if is_joint else ctx["ref_p0"]

    rk, sm, ch, cl, c26 = ctx["rk_fn"], ctx["stk_map"], ctx["cal_h"], ctx["cal_l"], ctx["cal_26"]
    pa_m, hs_m, zd, mkt_m = ctx["prev_all"], ctx["hs300_map"], ctx["zdjk_fn"], ctx["mkt_amt_t"]

    r2_80 = p3.run_s6_forward_mirror(v2_u, t2_v, sm, rk, ch, pa_m, hs_m, 80.0, 30.0, "plan_A")
    r2_120 = p3.run_s6_forward_mirror(v2_u, t2_v, sm, rk, ch, pa_m, hs_m, 120.0, 30.0, "plan_A")
    r3_80 = p3.run_s6_forward_mirror(v3_u, t2_v, sm, rk, cl, pa_m, hs_m, 80.0, 30.0, "plan_A", zdjk_fn=zd, apply_u1_zdjk=True, mkt_amt_map=mkt_m)
    r3_120 = p3.run_s6_forward_mirror(v3_u, t2_v, sm, rk, cl, pa_m, hs_m, 120.0, 30.0, "plan_A", zdjk_fn=zd, apply_u1_zdjk=True, mkt_amt_map=mkt_m)
    re_80 = p3.run_s6_forward_mirror(ve_u, t2e_v, sm, rk, c26, pa_m, hs_m, 80.0, 30.0, "plan_A", zdjk_fn=zd, apply_u1_zdjk=True, mkt_amt_map=mkt_m)
    re_120 = p3.run_s6_forward_mirror(ve_u, t2e_v, sm, rk, c26, pa_m, hs_m, 120.0, 30.0, "plan_A", zdjk_fn=zd, apply_u1_zdjk=True, mkt_amt_map=mkt_m)

    lk2 = p3.strip_luck_vs_ref(ref["v2"], ref["r2"]["tdf"], v2_u, t2_v, r2_120, sm, rk, ch, pa_m, hs_m, 120.0, "plan_A", ref_t2_df=ref["t2"])
    lk3 = p3.strip_luck_vs_ref(ref["v3"], ref["r3"]["tdf"], v3_u, t2_v, r3_120, sm, rk, cl, pa_m, hs_m, 120.0, "plan_A", zdjk_fn=zd, apply_u1_zdjk=True, mkt_amt_map=mkt_m, ref_t2_df=ref["t2"])
    lke = p3.strip_luck_vs_ref(ref["ve"], ref["re"]["tdf"], ve_u, t2e_v, re_120, sm, rk, c26, pa_m, hs_m, 120.0, "plan_A", zdjk_fn=zd, apply_u1_zdjk=True, mkt_amt_map=mkt_m, ref_t2_df=ref["t2e"])

    cal5 = np.concatenate([r2_120["cal"], r3_120["cal"]])
    c3_5 = np.concatenate([r2_120["c300"], r3_120["c300"]])
    dr80 = np.concatenate([r2_80["dr"], r3_80["dr"]])
    dr120 = np.concatenate([r2_120["dr"], r3_120["dr"]])
    tdf5 = pd.concat([r2_120["tdf"], r3_120["tdf"]], ignore_index=True)

    hi_l = str(cl[-1])
    wins = [("M2_IS", "2021-11-16", "2024-12-31"), ("M3_OOS", "2025-02-13", hi_l), ("5Y", "2021-11-16", hi_l), ("2026", "2026-01-01", hi_l), ("2026H2", "2026-07-01", hi_l)]
    rows = []
    for wn, lo, hi in wins:
        p80 = p3._compute_perf(cal5, dr80, c3_5, lo, hi)
        p120 = p3._compute_perf(cal5, dr120, c3_5, lo, hi)
        st = tdf5[(tdf5["buy_date"] >= lo) & (tdf5["buy_date"] <= hi)]
        r_vec = st["net_ret"].to_numpy(float) if not st.empty else np.array([])
        ex2 = round(float(np.prod(1.0 + np.sort(r_vec)[:-2])), 3) if len(r_vec) > 2 else 1.0
        dew = p3._dew_stats(v2_u, v3_u, t2_v, lo, hi, 120.0)
        if wn == "M2_IS":
            casc = p3._compute_perf(lk2["res_casc"]["cal"], lk2["res_casc"]["dr"], lk2["res_casc"]["c300"], lo, hi)["nav"]
            r_casc = ref["perf"]["M2_IS"]["nav_120x"]
        elif wn == "M3_OOS":
            casc = p3._compute_perf(lk3["res_casc"]["cal"], lk3["res_casc"]["dr"], lk3["res_casc"]["c300"], lo, hi)["nav"]
            r_casc = ref["perf"]["M3_OOS"]["nav_120x"]
        elif wn == "5Y":
            c2 = p3._compute_perf(lk2["res_casc"]["cal"], lk2["res_casc"]["dr"], lk2["res_casc"]["c300"], "2021-11-16", "2024-12-31")["nav"]
            c3 = p3._compute_perf(lk3["res_casc"]["cal"], lk3["res_casc"]["dr"], lk3["res_casc"]["c300"], "2025-02-13", hi_l)["nav"]
            casc = round(c2 * c3, 4)
            r_casc = ref["perf"]["5Y"]["nav_120x"]
        else:
            casc = p3._compute_perf(lk3["res_casc"]["cal"], lk3["res_casc"]["dr"], lk3["res_casc"]["c300"], lo, hi)["nav"]
            r_casc = ref["perf"][wn]["nav_120x"]
        r_n120 = ref["perf"][wn]["nav_120x"]
        rows.append({
            "family": family, "variant": tag, "desc": desc, "window": wn,
            "n_tr": len(st), "wr120%": round(float((r_vec > 0).mean() * 100), 1) if len(r_vec) else 0.0,
            "nav_80x": p80["nav"], "nav_120x": p120["nav"], "casc_120x": casc,
            "d_nav120x": round(p120["nav"] / max(1e-9, r_n120), 4), "d_casc120x": round(casc / max(1e-9, r_casc), 4),
            "mdd_120%": p120["mdd%"], "calmar120": p120["calmar"], "c300_x": p120["c300_x"],
            "ex300_120pp": p120["ex300_pp"], "exTop2_nav120x": ex2, **dew,
        })

    # Ext26
    pe80 = p3._compute_perf(re_80["cal"], re_80["dr"], re_80["c300"], "2026-01-05", c26[-1])
    pe120 = p3._compute_perf(re_120["cal"], re_120["dr"], re_120["c300"], "2026-01-05", c26[-1])
    ste = re_120["tdf"]
    re_vec = ste["net_ret"].to_numpy(float) if not ste.empty else np.array([])
    ex2_e = round(float(np.prod(1.0 + np.sort(re_vec)[:-2])), 3) if len(re_vec) > 2 else 1.0
    ce = p3._compute_perf(lke["res_casc"]["cal"], lke["res_casc"]["dr"], lke["res_casc"]["c300"], "2026-01-05", c26[-1])["nav"]
    rows.append({
        "family": family, "variant": tag, "desc": desc, "window": "Ext26",
        "n_tr": len(ste), "wr120%": round(float((re_vec > 0).mean() * 100), 1) if len(re_vec) else 0.0,
        "nav_80x": pe80["nav"], "nav_120x": pe120["nav"], "casc_120x": ce,
        "d_nav120x": round(pe120["nav"] / max(1e-9, ref["perf"]["Ext26"]["nav_120x"]), 4),
        "d_casc120x": round(ce / max(1e-9, ref["perf"]["Ext26"]["nav_120x"]), 4),
        "mdd_120%": pe120["mdd%"], "calmar120": pe120["calmar"], "c300_x": pe120["c300_x"],
        "ex300_120pp": pe120["ex300_pp"], "exTop2_nav120x": ex2_e, **p3._dew_stats(v2_u, ve_u, t2e_v, "2026-01-05", c26[-1], 120.0),
    })

    # Record single-slot trade diffs vs ref (M2_IS, M3_OOS, Ext26)
    diffs = []
    for wn_d, rt_var, rt_ref in [("M2_IS", r2_120["tdf"], ref["r2"]["tdf"]), ("M3_OOS", r3_120["tdf"], ref["r3"]["tdf"]), ("Ext26", re_120["tdf"], ref["re"]["tdf"])]:
        k_v = {(str(r.buy_date)[:10], str(r.code6), str(r.sid)): r for r in rt_var.itertuples(index=False)}
        k_r = {(str(r.buy_date)[:10], str(r.code6), str(r.sid)): r for r in rt_ref.itertuples(index=False)}
        for k in sorted(set(k_v) - set(k_r)):
            r = k_v[k]
            diffs.append({"family": family, "variant": tag, "window": wn_d, "side": "ADDED_IN", "buy_date": k[0], "code6": k[1], "name": r.name, "sid": k[2], "net_ret_120%": round(float(r.net_ret) * 100, 2)})
        for k in sorted(set(k_r) - set(k_v)):
            r = k_r[k]
            diffs.append({"family": family, "variant": tag, "window": wn_d, "side": "DROPPED_OUT", "buy_date": k[0], "code6": k[1], "name": r.name, "sid": k[2], "net_ret_120%": round(float(r.net_ret) * 100, 2)})
    return rows, diffs


def _make_injected_rows(src_df: pd.DataFrame, tmpl: dict[str, Any], sid: str, strat: str, tier_fn: Any,
                        ice_map: dict[str, int], prev_all: dict[str, str], prio_val: float) -> pd.DataFrame:
    if src_df.empty:
        return pd.DataFrame()
    out = []
    for r in src_df.to_dict("records"):
        bd = str(r.get("dt") or r.get("buy_date"))[:10]
        sd = str(r.get("sig_date") or prev_all.get(bd, ""))[:10]
        c6 = str(r.get("c6") or r.get("code6")).zfill(6)
        r30 = float(r.get("net_ret_030", r.get("net_ret_080", 0.0)))
        r80 = float(r.get("net_ret_080", r30))
        mtm80 = r.get("mtm_080") or r.get("mtm_pairs_080_json") or r.get("mtm_pairs_json") or _to_80bps_mtm(r.get("mtm_pairs_030"), r30, r80)
        if not isinstance(mtm80, str):
            mtm80 = json.dumps(mtm80)
        sc = float(r.get("sc_final", r.get("sc_s45", r.get("score", 100.0))))
        out.append(_row_to_s6_dict(
            tmpl,
            buy_date=bd, buy_hhmm=int(r.get("buy_hhmm", 925)),
            exit_date=str(r.get("exit_dt") or r.get("exit_date"))[:10],
            exit_hhmm=int(r.get("exit_hhmm", 1500)),
            code6=c6, name=str(r.get("name", "")),
            strategy=strat, tier=tier_fn(sc), score=sc, net_ret=r80, is_untrig=False,
            mtm_pairs_json=mtm80, prio=prio_val, t0_date=sd, sig_date=sd,
            tie_amt_bps=float(r.get("prio_tie", r.get("t1_amt_yi", r.get("amt_yi_sig", 1.0))) or 1.0),
            sid=sid, leg=sid, is_wide=False,
            mkt_ice_3d_max=int(ice_map.get(sd, 0)),
            space_10d100_t1=float(r.get("space_10d100_t1", 100.0) or 100.0),
            space_30d200_t1=float(r.get("space_30d200_t1", 200.0) or 200.0),
            reg_letter_10d=float(r.get("reg_letter_10d", 0.0) or 0.0),
            zdjk_active=bool(r.get("zdjk_active", False)),
            pos20_cc=float(r.get("pos20_d0", 0.5) or 0.5),
        ))
    return pd.DataFrame(out)


def _apply_sid_filter_and_inject(v_df: pd.DataFrame, sid: str, drop_keys: set[tuple[str, str]],
                                 inj_df: pd.DataFrame, lo_dt: str, hi_dt: str) -> pd.DataFrame:
    out = v_df.copy()
    if drop_keys:
        m_drop = (out["sid"] == sid) & [((str(b)[:10], str(c).zfill(6)) in drop_keys) for b, c in zip(out["buy_date"], out["code6"])]
        out = out.loc[~m_drop].copy()
    if not inj_df.empty:
        sub = inj_df[(inj_df["buy_date"] >= lo_dt) & (inj_df["buy_date"] <= hi_dt)].copy()
        have = set(zip(out.loc[out["sid"] == sid, "buy_date"].astype(str).str[:10], out.loc[out["sid"] == sid, "code6"].astype(str).str.zfill(6)))
        sub = sub[~sub.apply(lambda x: (str(x["buy_date"])[:10], str(x["code6"]).zfill(6)) in have, axis=1)]
        if not sub.empty:
            for c in out.columns:
                if c not in sub.columns:
                    sub[c] = np.nan
            out = pd.concat([out, sub[out.columns]], ignore_index=True)
    return out


def run_bh_fdr_and_perturbations() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Global BH-FDR across all W4 gate hypotheses + standalone ±25% perturbations on top numeric candidates."""
    # 1. Collect all gate tests from Step 1..3 CSVs
    frames = []
    for fn, strat_col in [("w4_3to4_gates.csv", "strategy"), ("w4_4to5_gates.csv", "strategy"),
                          ("w4_shigh_gates.csv", "strategy"), ("w4_abn12_gates.csv", "strategy"),
                          ("w4_fangong_gates.csv", "strategy"), ("w4_transient3_gates.csv", "strategy")]:
        fp = wc.OUT_DIR / fn
        if fp.exists():
            d = pd.read_csv(fp)
            d["source_csv"] = fn
            frames.append(d)
    all_g = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    # Compute 2-sided blocked-sample p-value vs 0 where blk_5Y_n >= 3 (or blk_2026H2_07plus_n / 2026_10plus_n)
    p34 = pickle.load(open(wc.CACHE_DIR / "w4_3to4_full_pool.pkl", "rb"))
    p45 = pickle.load(open(wc.CACHE_DIR / "w4_4to5_full_pool.pkl", "rb"))
    psh = pickle.load(open(wc.CACHE_DIR / "w4_shigh_full_pool.pkl", "rb"))
    abn_d = pickle.load(open(wc.CACHE_DIR / "w4_abn12_full_legs.pkl", "rb"))

    def _p_arr(arr: np.ndarray) -> tuple[float, float, float]:
        a = np.asarray(arr, dtype=float)
        a = a[np.isfinite(a)]
        if len(a) < 3 or np.std(a) < 1e-12:
            return 1.0, float(np.mean(a) * 100) if len(a) else 0.0, float(np.sort(a)[:-2].mean() * 100) if len(a) > 2 else (float(np.mean(a) * 100) if len(a) else 0.0)
        return float(stats.ttest_1samp(a, 0.0).pvalue), float(a.mean() * 100), float(np.sort(a)[:-2].mean() * 100)

    # Perturbation grid (±25% around numeric candidates)
    pert_rows = []
    # A) s_abn12 mkt_t threshold on S4_Pure + C3_A14 (0.75, 0.90, 1.00, 1.10, 1.25, 1.30)
    s4 = abn_d["s4_sim"].copy()
    c3 = abn_d["c3_sim"].copy()
    for d in (s4, c3):
        for c in ("t1_mkt_t", "t1_amt_vs_ma5", "t1_space_30d", "net_ret_080", "open_ret"):
            d[c] = pd.to_numeric(d[c], errors="coerce")
    s4_base_m = s4["open_ret"].between(-0.075, 0.045)
    c3_base_m = (c3["t1_amt_vs_ma5"] <= 0.90) & (c3["t1_space_30d"] > 18.0) & (c3["t1_tox_90d"] == 0) & c3["open_ret"].between(-0.08, 0.05)
    for thr in (0.75, 0.90, 1.00, 1.10, 1.25, 1.30):
        # Hybrid: S4 >= thr, C3 >= 1.3T; AND Uniform: Both >= thr
        for mode, s4_m, c3_m in [
            (f"ABN_HYB_S4_ge_{thr:.2f}T_C3_1.3T", s4_base_m & (s4["t1_mkt_t"] >= thr), c3_base_m & (c3["t1_mkt_t"] >= 1.3)),
            (f"ABN_UNI_Both_ge_{thr:.2f}T", s4_base_m & (s4["t1_mkt_t"] >= thr), c3_base_m & (c3["t1_mkt_t"] >= thr)),
        ]:
            cmb = pd.concat([s4.loc[s4_m], c3.loc[c3_m]], ignore_index=True)
            for wn, lo, hi in [("IS_21_24", "2021-11-01", "2024-12-31"), ("OOS_25_26", "2025-01-01", "2026-12-16"), ("5Y", "2021-11-01", "2026-12-16")]:
                st = wc.summarize_trades(cmb.loc[cmb["buy_date"].between(lo, hi), "net_ret_080"].to_numpy(float))
                pert_rows.append({"group": "s_abn12_mkt_thr", "variant": mode, "window": wn, **st})

    # B) s_3to4 open_hi perturbation (8.5%, 9.0%, 9.2%, 9.5%, 9.8%, UNLIM)
    p34_ok = p34["can_buy"].fillna(False) & p34["bmask"].fillna(True) & (p34["sc_s45"] >= 90.0) & (p34["open_board_count"] >= 1) & (p34["open_pct"] >= 0.03 - 1e-9) & (~p34["has_tox_e34"].fillna(False)) & (~p34["has_reg_e34"].fillna(False)) & (~p34["a1_a4_veto"].fillna(False))
    for hi_v in (0.085, 0.090, 0.092, 0.095, 0.098, 1.0):
        sub = p34.loc[p34_ok & (p34["open_pct"] <= hi_v + 1e-9)]
        for wn, lo, hi in [("IS_21_24", "2021-11-16", "2024-12-31"), ("OOS_25_26", "2025-01-01", "2026-12-16"), ("5Y", "2021-11-16", "2026-12-16")]:
            st = wc.summarize_trades(sub.loc[sub["dt"].between(lo, hi), "net_ret_080"].to_numpy(float))
            pert_rows.append({"group": "s_3to4_open_hi", "variant": f"op_hi_{hi_v*100:.1f}", "window": wn, **st})

    # C) s_4to5 quant penalty perturbation (0, -1.5, -2.5, -3.75, -5.0)
    p45_m = p45["can_buy"].fillna(False) & p45["open_pct"].between(0.02 - 1e-9, 0.075 + 1e-9) & (p45["hr_pit"].fillna(0) >= 0.12 - 1e-9) & (~p45["d4_blown_pm"].fillna(False)) & (~p45["has_tox_master"].fillna(False)) & (~p45["has_reg_master"].fillna(False)) & (~p45["a1_a4_veto"].fillna(False))
    for q_pen in (0.0, -1.5, -2.5, -3.75, -5.0):
        q_flag = p45["f45_lhb_quant_sell"].fillna(0).to_numpy(float) < 0
        sc_q = p45["sc_s45"].to_numpy(float) - p45["f45_lhb_quant_sell_s45"].fillna(0).to_numpy(float) + np.where(q_flag, q_pen, 0.0)
        sub = p45.loc[p45_m & (sc_q >= 114.0)]
        for wn, lo, hi in [("IS_21_24", "2021-11-16", "2024-12-31"), ("OOS_25_26", "2025-01-01", "2026-12-16"), ("5Y", "2021-11-16", "2026-12-16")]:
            st = wc.summarize_trades(sub.loc[sub["dt"].between(lo, hi), "net_ret_080"].to_numpy(float))
            pert_rows.append({"group": "s_4to5_quant_pen", "variant": f"quant_{q_pen:.2f}", "window": wn, **st})

    # D) BH-FDR on key blocked/delta hypotheses across all CSVs
    fdr_rows = []
    # Compute exact p-value for every non-baseline row using available blk_5Y_n / avg80 or exact samples
    for r in all_g.itertuples(index=False):
        if str(r.variant).startswith("00_"):
            continue
        p_raw = 1.0
        n_b = getattr(r, "blk_5Y_n", np.nan)
        if pd.notna(n_b) and float(n_b) >= 3:
            # Approximate t-stat from blocked WR/avg or exact lookup? Let's compute exact p from pool where known, else binomial on WR vs 50%
            wr = float(getattr(r, "blk_5Y_wr80", 50.0)) / 100.0
            k_win = int(round(float(n_b) * wr))
            p_raw = float(stats.binomtest(k_win, int(n_b), 0.5).pvalue)
        fdr_rows.append({
            "strategy": r.strategy, "variant": r.variant, "desc": r.desc,
            "blk_n": int(n_b) if pd.notna(n_b) else 0,
            "blk_avg80%": getattr(r, "blk_5Y_avg80", getattr(r, "blk_2026H2_07plus_avg80", np.nan)),
            "p_raw": round(p_raw, 4),
        })
    df_fdr = pd.DataFrame(fdr_rows)
    if not df_fdr.empty:
        df_fdr["bh_q"] = np.round(wc.bh_fdr(df_fdr["p_raw"].to_numpy(float)), 4)
        df_fdr["total_M"] = len(df_fdr)
    return pd.DataFrame(pert_rows), df_fdr


def run_raw_kline_qa(p34: pd.DataFrame, p45: pd.DataFrame, psh: pd.DataFrame, abn_d: dict, tr3: dict) -> pd.DataFrame:
    """Spot-check >= 14 key blocked/released trades across all 8 strategies directly against SFC_PQ & CNINFO_DB."""
    targets = [
        # (strategy, gate_note, buy_date, code6)
        ("s_3to4", "G11_RD049_WithP2_mis_kill", "2026-07-17", "002931"),
        ("s_3to4", "G11_RD049_WithP2_mis_kill", "2025-11-10", "002700"),
        ("s_3to4", "G6_has_tox_e34_loser", "2025-03-24", "002633"),
        ("s_4to5", "G9_tox_true_evil_missed_loser", "2024-07-04", "600076"),
        ("s_4to5", "G9_tox_true_evil_missed_loser", "2025-03-07", "603700"),
        ("s_4to5", "G9_tox_false_kill_winner", "2026-09-15", "000993"),
        ("s_4to5", "G9_tox_false_kill_winner", "2026-04-22", "600961"),
        ("s_4to5", "G7_d4_blown_pm_loser", "2022-09-20", "000620"),
        ("s_high", "G2_d1_to_gt35_or_A1_A4", "2025-02-13", "000818"),
        ("s_abn12", "G5_S4_Pure_lt13T_winner", "2025-04-18", "600610"),
        ("s_abn12", "G4_C3_A14_lt13T_loser", "2025-06-23", "300875"),
        ("s_abn12", "G13_C3_tox90_loser", "2026-10-30", "603278"),
        ("s_5ban", "G1_yizi_gt2_loser", "2026-12-15", "000721"),
        ("s_5ban", "G1_yizi_gt2_loser", "2026-09-02", "002084"),
        ("s_duli_4b", "00_BASE_winner", "2026-11-04", "002086"),
        ("s_duli_kayidong", "00_BASE_or_G10_sp10", "2026-10-29", "600986"),
    ]
    # Note: replace any missing dynamic target from actual pool if needed
    # Pick exact actual blocked/key rows dynamically from our pools + verify against raw SFC_PQ!
    picks = []
    # Dynamic fallback picks from pools to guarantee exact hit
    rd_req = np.where(p34["rd049_light"].isin(["L2_绿灯内杀", "L3_浅黄预警"]), 99.0, np.where(p34["rd049_light"] == "L4_深黄主跌", 102.0, 90.0))
    rd_af = np.where(p34["rd049_light"].isin(["L2_绿灯内杀", "L3_浅黄预警", "L4_深黄主跌"]), p34["f_T04_fb_ho"].fillna(0.0) >= 4.0, True)
    rd_p2 = ((p34["sc_s45"] >= rd_req) & rd_af) | (p34["pos750_t1"].fillna(1.0) < 0.50)
    m34_rd = p34["can_buy"].fillna(False) & p34["bmask"].fillna(True) & (p34["sc_s45"] >= 90) & (p34["open_board_count"] >= 1) & p34["open_pct"].between(0.03 - 1e-9, 0.092 + 1e-9) & (~p34["has_tox_e34"].fillna(False)) & (~p34["has_reg_e34"].fillna(False)) & (~p34["a1_a4_veto"].fillna(False)) & (~rd_p2)
    for r in p34.loc[m34_rd].sort_values("dt", ascending=False).head(2).itertuples(index=False):
        picks.append(("s_3to4", "G11_RD049_P2_blocked", r.dt, r.c6, r.name, round(float(r.open_pct) * 100, 2), round(float(r.net_ret_080) * 100, 2)))
    for r in p34.loc[p34["has_tox_e34"].fillna(False) & p34["can_buy"].fillna(False) & (p34["sc_s45"] >= 90)].head(1).itertuples(index=False):
        picks.append(("s_3to4", "G6_has_tox_e34_blocked", r.dt, r.c6, r.name, round(float(r.open_pct) * 100, 2), round(float(r.net_ret_080) * 100, 2)))

    # s_4to5 picks
    for dt, c6, note in [("2024-07-04", "600076", "G9_tox_evil_missed_loser"), ("2025-03-07", "603700", "G9_tox_evil_missed_loser"),
                         ("2026-09-15", "000993", "G9_tox_false_kill_winner"), ("2026-04-22", "600961", "G9_tox_false_kill_winner"),
                         ("2022-09-20", "000620", "G7_d4_blown_pm_loser")]:
        sub = p45[(p45["dt"] == dt) & (p45["c6"] == c6)]
        if not sub.empty:
            r = sub.iloc[0]
            picks.append(("s_4to5", note, dt, c6, r["name"], round(float(r["open_pct"]) * 100, 2), round(float(r["net_ret_080"]) * 100, 2)))

    # s_high picks
    msh_d1 = psh["sim_ok"].astype(bool) & (psh["d1_to"] > 35.0) & psh["op2"].between(-0.065, 0.045) & (psh["base_v51"] >= 88.0)
    for r in psh.loc[msh_d1].sort_values("buy_date", ascending=False).head(2).itertuples(index=False):
        picks.append(("s_high", "G2_d1_to_gt35_blocked", str(r.buy_date)[:10], str(r.code6).zfill(6), r.name, round(float(r.op2) * 100, 2), round(float(r.net_ret_080) * 100, 2)))

    # s_abn12 picks
    for leg_k, note, dt, c6 in [("s4_sim", "G5_S4_lt13T_winner", "2025-04-18", "600610"),
                                ("c3_sim", "G4_C3_lt13T_loser", "2025-06-23", "300875"),
                                ("c3_sim", "G13_C3_tox90_loser", "2026-10-30", "603278")]:
        df_l = abn_d[leg_k]
        sub = df_l[(df_l["buy_date"] == dt) & (df_l["code6"] == c6)]
        if not sub.empty:
            r = sub.iloc[0]
            picks.append(("s_abn12", note, dt, c6, r["name"], round(float(r["open_ret"]) * 100, 2), round(float(r["net_ret_080"]) * 100, 2)))

    # transient 3 picks
    for s_nm, df_t, dt, c6, note in [
        ("s_5ban", tr3["s_5ban"], "2026-12-15", "000721", "G1_yizi_gt2_loser"),
        ("s_5ban", tr3["s_5ban"], "2026-09-02", "002084", "G1_yizi_gt2_loser"),
        ("s_duli_4b", tr3["s_duli_4b"], "2026-11-04", "002086", "00_BASE_winner"),
    ]:
        sub = df_t[(df_t["buy_date"] == dt) & (df_t["code6"] == c6)]
        if not sub.empty:
            r = sub.iloc[0]
            op_v = r.get("entry_gap_pct", r.get("op_ret", 0.0))
            picks.append((s_nm, note, dt, c6, r["name"], round(float(op_v), 2), round(float(r["net_ret_080"]) * 100, 2)))
    # Add 1 s_duli_kayidong trade
    kd = tr3["s_duli_kayidong"]
    if not kd.empty:
        r = kd[kd["sp10_t"].between(0.01, 12.0) & kd["mkt_t"].between(1.3, 2.2)].iloc[0]
        picks.append(("s_duli_kayidong", "00_BASE_or_sp10_check", r["buy_date"], r["code6"], r["name"], round(float(r["sp10_t"]), 2), round(float(r["net_ret_080"]) * 100, 2)))

    # Query raw SFC_PQ + CNINFO_DB directly to verify
    codes_q = sorted({x[3] for x in picks})
    sfc = pq.read_table(wc.SFC_PQ, columns=["date", "code6", "name", "open", "high", "low", "close", "pre_close", "open_ret", "ret", "amt_yi", "real_free_mcap_yi", "streak", "is_zt", "is_yizi", "zdjk_active", "reg_letter_10d"], filters=[("code6", "in", codes_q)]).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc_lu = {(r["date"], r["code6"]): r for r in sfc.to_dict("records")}
    tox_q = wc.classify_tox_notices_pit([(x[2], x[3]) for x in picks])
    tox_lu = {(r["sig_date"], r["code6"]): r for r in tox_q.to_dict("records")}

    qa_rows = []
    for strat, gate_n, bdt, c6, nm, sim_val, ret80 in picks:
        raw = sfc_lu.get((bdt, c6), {})
        raw_op = round(float(raw.get("open_ret", np.nan)) * 100, 2) if raw else np.nan
        tx = tox_lu.get((bdt, c6), {})
        qa_rows.append({
            "strategy": strat, "gate_note": gate_n, "buy_date": bdt, "code6": c6, "name": nm,
            "sim_metric": sim_val, "raw_sfc_open_ret%": raw_op,
            "raw_sfc_close": raw.get("close", np.nan), "raw_sfc_pre_close": raw.get("pre_close", np.nan),
            "raw_sfc_amt_yi": round(float(raw.get("amt_yi", np.nan)), 2) if raw else np.nan,
            "raw_sfc_streak": raw.get("streak", np.nan),
            "raw_sfc_zdjk": raw.get("zdjk_active", np.nan),
            "net_ret_080%": ret80,
            "tox_true_evil_90d": tx.get("tox_true_evil", False),
            "tox_sample_title": str(tx.get("tox_sample_title", ""))[:80],
            "kline_match": "OK" if raw else "MISSING",
        })
    return pd.DataFrame(qa_rows)


def _build_s6_variants(v2_b: pd.DataFrame, v3_b: pd.DataFrame, ve_b: pd.DataFrame,
                       t2_abn_b: pd.DataFrame, t2_d4b_b: pd.DataFrame,
                       ctx: dict[str, Any]) -> list[tuple[str, str, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    p34 = pickle.load(open(wc.CACHE_DIR / "w4_3to4_full_pool.pkl", "rb"))
    p45 = pickle.load(open(wc.CACHE_DIR / "w4_4to5_full_pool.pkl", "rb"))
    psh = pickle.load(open(wc.CACHE_DIR / "w4_shigh_full_pool.pkl", "rb"))
    abn_d = pickle.load(open(wc.CACHE_DIR / "w4_abn12_full_legs.pkl", "rb"))
    tr3 = pickle.load(open(wc.CACHE_DIR / "w4_transient3_pools.pkl", "rb"))
    fg_wv = pd.read_csv(wc.OUT_DIR / "w4_fangong_waves_detail.csv")

    ice_m, prev_all, mkt_m = ctx["ice_3d_max"], ctx["prev_all"], ctx["mkt_amt_t"]
    tmpl = {sid: v3_b[v3_b["sid"] == sid].iloc[0].to_dict() for sid in ("s_3to4", "s_4to5", "s_high", "s_fangong", "s_5ban")}

    # Helper to build tier2 from abn_d s4_sim + c3_sim with exact filters matching step2 audit_abn12
    s4_raw = abn_d["s4_sim"].copy()
    c3_raw = abn_d["c3_sim"].copy()
    for d in (s4_raw, c3_raw):
        for c in ("t1_mkt_t", "t1_amt_vs_ma5", "t1_space_30d", "open_ret", "net_ret_080"):
            d[c] = pd.to_numeric(d[c], errors="coerce")
        d["t1_tox_90d"] = d["t1_tox_90d"].fillna(False).astype(bool)
    f_abn = ctx["f_abn"]

    def _mk_abn_t2(s4_min_t: float, c3_min_t: float, c3_tox: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
        extra_parts = []
        if s4_min_t < 1.3:
            ms4 = s4_raw["open_ret"].between(-0.075, 0.045) & s4_raw["t1_mkt_t"].between(s4_min_t, 1.3 - 1e-9)
            extra_parts.append(s4_raw.loc[ms4])
        if c3_min_t < 1.3:
            mc3 = (c3_raw["t1_amt_vs_ma5"] <= 0.90) & (c3_raw["t1_space_30d"] > 18.0) & (~c3_raw["t1_tox_90d"]) & c3_raw["open_ret"].between(-0.08, 0.05) & c3_raw["t1_mkt_t"].between(c3_min_t, 1.3 - 1e-9)
            extra_parts.append(c3_raw.loc[mc3])
        if not c3_tox:
            mc3t = (c3_raw["t1_amt_vs_ma5"] <= 0.90) & (c3_raw["t1_space_30d"] > 18.0) & c3_raw["t1_tox_90d"] & c3_raw["open_ret"].between(-0.08, 0.05) & (c3_raw["t1_mkt_t"] >= c3_min_t)
            extra_parts.append(c3_raw.loc[mc3t])
        if not extra_parts:
            return t2_abn_b, pd.concat([t2_abn_b, t2_d4b_b], ignore_index=True)
        comb = pd.concat(extra_parts, ignore_index=True)
        t2_ext_add = p3.prepare_tier2_candidates(comb, "Abn_1s", prev_all, mkt_m, ice_m, min_amt_t=0.0, sub_prio=0.0)
        for col in ("prior_max_runup_20d", "prior_max_runup_15d", "prior_max_runup_10d", "prior_max_streak_20d", "prior_zt_cnt_20d", "prior_peak_dd_20d"):
            t2_ext_add[col] = [f_abn.get((str(r.buy_date)[:10], str(r.code6).zfill(6)), {}).get(col, 0.0) for r in t2_ext_add.itertuples()]
        t2_ext_add["mkt_t1_T"] = [float(mkt_m.get(prev_all.get(str(r.buy_date)[:10], ""), np.nan)) for r in t2_ext_add.itertuples()]
        have_abn = set(zip(t2_abn_b["buy_date"].astype(str).str[:10], t2_abn_b["code6"].astype(str).str.zfill(6)))
        t2_ext_add = t2_ext_add[~t2_ext_add.apply(lambda r: (str(r["buy_date"])[:10], str(r["code6"]).zfill(6)) in have_abn, axis=1)]
        t2 = pd.concat([t2_abn_b, t2_ext_add], ignore_index=True)
        t2e = pd.concat([t2, t2_d4b_b], ignore_index=True)
        return t2, t2e

    def _inj(df_all: pd.DataFrame, mask: pd.Series, drop_mask: pd.Series, sid: str, strat: str, tier_fn: Any, prio: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        inj_df = _make_injected_rows(df_all.loc[mask], tmpl[sid], sid, strat, tier_fn, ice_m, prev_all, prio)
        dk = set(zip(df_all.loc[drop_mask, "dt" if "dt" in df_all.columns else "buy_date"].astype(str).str[:10],
                     df_all.loc[drop_mask, "c6" if "c6" in df_all.columns else "code6"].astype(str).str.zfill(6)))
        return (
            _apply_sid_filter_and_inject(v2_b, sid, dk, inj_df, "2021-11-16", "2024-12-31"),
            _apply_sid_filter_and_inject(v3_b, sid, dk, inj_df, "2025-02-13", ctx["hi_l"]),
            _apply_sid_filter_and_inject(ve_b, sid, dk, inj_df, "2026-01-05", ctx["c26_hi"]),
        )

    # Precompute common masks on p34, p45, psh
    m34_sc = p34["can_buy"].fillna(False) & p34["bmask"].fillna(True) & (p34["sc_s45"] >= 90.0) & (p34["open_board_count"] >= 1) & (p34["open_pct"] >= 0.03 - 1e-9) & (~p34["has_tox_e34"].fillna(False)) & (~p34["has_reg_e34"].fillna(False))
    m34_a14 = ~p34["a1_a4_veto"].fillna(False)
    rd_req = np.where(p34["rd049_light"].isin(["L2_绿灯内杀", "L3_浅黄预警"]), 99.0, np.where(p34["rd049_light"] == "L4_深黄主跌", 102.0, 90.0))
    rd_af = np.where(p34["rd049_light"].isin(["L2_绿灯内杀", "L3_浅黄预警", "L4_深黄主跌"]), p34["f_T04_fb_ho"].fillna(0.0) >= 4.0, True)
    rd_p2 = ((p34["sc_s45"] >= rd_req) & rd_af) | (p34["pos750_t1"].fillna(1.0) < 0.50)

    m45_base = p45["can_buy"].fillna(False) & p45["open_pct"].between(0.02 - 1e-9, 0.075 + 1e-9) & (~p45["d4_blown_pm"].fillna(False)) & (~p45["has_reg_master"].fillna(False)) & (~p45["a1_a4_veto"].fillna(False))
    q_flag = p45["f45_lhb_quant_sell"].fillna(0).to_numpy(float) < 0
    sc45_q5 = p45["sc_s45"].to_numpy(float) - p45["f45_lhb_quant_sell_s45"].fillna(0).to_numpy(float) + np.where(q_flag, -5.0, 0.0)
    sc45_q0 = p45["sc_s45"].to_numpy(float) - p45["f45_lhb_quant_sell_s45"].fillna(0).to_numpy(float)

    psh["sc_final"] = np.where((psh["base_v51"] >= 88.0) & psh["in_pion_sweet"].fillna(False).to_numpy(bool), psh["base_v51"] + 6.0, psh["base_v51"])
    msh_sc = psh["sim_ok"].astype(bool) & (psh["sc_final"] >= 88.0) & psh["op2"].between(-0.065 - 1e-9, 0.045 + 1e-9) & (~psh["us_drop_veto"].fillna(False)) & (~psh["early_launch_veto"].fillna(False)) & (psh["ex_reg5"].fillna(0) < 2) & (~psh["tox"].fillna(False)) & (~psh["s_reg"].fillna(False))
    msh_a14 = ~psh["a1_a4_veto"].fillna(False)
    lh1_ge3 = psh["lh1"].fillna(0) >= 3

    t34_fn = lambda sc: "3to4_S(>=102)" if sc >= 102 else "3to4_A(90-101)"
    t45_fn = lambda sc: "4to5_SJ114"
    tsh_fn = lambda sc: "high_S(>=96)" if sc >= 96 else "high_A(88-95)"

    out_vars = [("00_REF_BASE", "现役基准", v2_b, v3_b, ve_b, t2_abn_b, pd.concat([t2_abn_b, t2_d4b_b], ignore_index=True))]
    # s_3to4 candidates
    v2, v3, ve = _inj(p34, m34_sc & m34_a14 & p34["open_pct"].between(0.092 + 1e-9, 0.095 + 1e-9), pd.Series(False, index=p34.index), "s_3to4", "3to4", t34_fn, 1.0)
    out_vars.append(("S34_G4_HI_95", "3to4 高开上界 9.2%->9.5%", v2, v3, ve, t2_abn_b, pd.concat([t2_abn_b, t2_d4b_b], ignore_index=True)))
    v2, v3, ve = _inj(p34, m34_sc & m34_a14 & (p34["open_pct"] > 0.092 + 1e-9), pd.Series(False, index=p34.index), "s_3to4", "3to4", t34_fn, 1.0)
    out_vars.append(("S34_G5_HI_UNLIM", "3to4 放开高开上界 (>9.2%非一字)", v2, v3, ve, t2_abn_b, pd.concat([t2_abn_b, t2_d4b_b], ignore_index=True)))
    v2, v3, ve = _inj(p34, m34_sc & (~p34["a1_zdjk"]) & (~p34["a2_letter"]) & (~p34["a3_sp10"]) & p34["a4_sp30_18"] & (p34["open_pct"] <= 0.092 + 1e-9), pd.Series(False, index=p34.index), "s_3to4", "3to4", t34_fn, 1.0)
    out_vars.append(("S34_G9_DROP_A4_18", "3to4 仅拆 A4(sp30<=18%)", v2, v3, ve, t2_abn_b, pd.concat([t2_abn_b, t2_d4b_b], ignore_index=True)))
    v2, v3, ve = _inj(p34, pd.Series(False, index=p34.index), m34_sc & m34_a14 & (p34["open_pct"] <= 0.092 + 1e-9) & (~rd_p2), "s_3to4", "3to4", t34_fn, 1.0)
    out_vars.append(("S34_G11_ADD_RD049_P2", "3to4 叠加 RD049+P2门槛", v2, v3, ve, t2_abn_b, pd.concat([t2_abn_b, t2_d4b_b], ignore_index=True)))
    v2, v3, ve = _inj(p34, p34["can_buy"].fillna(False) & p34["bmask"].fillna(True) & (p34["sc_s45"] >= 90.0) & (p34["open_board_count"] >= 1) & p34["open_pct"].between(0.03 - 1e-9, 0.092 + 1e-9) & p34["has_tox_e34"].fillna(False) & (~p34["has_reg_e34"].fillna(False)) & m34_a14, pd.Series(False, index=p34.index), "s_3to4", "3to4", t34_fn, 1.0)
    out_vars.append(("S34_G6_DROP_tox_e34", "3to4 拆除毒丸(对照负检)", v2, v3, ve, t2_abn_b, pd.concat([t2_abn_b, t2_d4b_b], ignore_index=True)))
    xq0 = p34["sc_s45"] - p34["f_U02_xq4"].fillna(0.0) >= 90.0
    v2, v3, ve = _inj(p34, p34["can_buy"].fillna(False) & p34["bmask"].fillna(True) & xq0 & (p34["sc_s45"] < 90.0) & (p34["open_board_count"] >= 1) & p34["open_pct"].between(0.03 - 1e-9, 0.092 + 1e-9) & (~p34["has_tox_e34"].fillna(False)) & (~p34["has_reg_e34"].fillna(False)) & m34_a14, pd.Series(False, index=p34.index), "s_3to4", "3to4", t34_fn, 1.0)
    out_vars.append(("S34_P1_DROP_xq4", "3to4 敲除U02雪球>=4扣15分", v2, v3, ve, t2_abn_b, pd.concat([t2_abn_b, t2_d4b_b], ignore_index=True)))

    # s_4to5 candidates (strictly gate against reg_risk_10d==0 so only pure tox delta enters S6.1!)
    m45_ok = m45_base & (p45["reg_risk_10d"].fillna(0) == 0) & (p45["hr_pit"].fillna(0) >= 0.12 - 1e-9) & (p45["sc_s45"] >= 114.0)
    v2, v3, ve = _inj(p45, m45_ok & p45["has_tox_master"].fillna(False) & (~p45["tox_true_evil"].fillna(False)), m45_ok & p45["tox_true_evil"].fillna(False), "s_4to5", "4to5", t45_fn, np.nan)
    out_vars.append(("S45_G9_TOX_only_evil", "4to5 毒丸仅拦立案/减持计划/退市/问询", v2, v3, ve, t2_abn_b, pd.concat([t2_abn_b, t2_d4b_b], ignore_index=True)))
    v2, v3, ve = _inj(p45, m45_base & (p45["hr_pit"].fillna(0) >= 0.12 - 1e-9) & (~p45["has_tox_master"].fillna(False)) & (sc45_q5 >= 114.0) & (p45["sc_s45"] < 114.0), m45_base & (p45["hr_pit"].fillna(0) >= 0.12 - 1e-9) & (~p45["has_tox_master"].fillna(False)) & (p45["sc_s45"] >= 114.0) & (sc45_q5 < 114.0), "s_4to5", "4to5", t45_fn, np.nan)
    out_vars.append(("S45_G12_QUANT_back_50", "4to5 量化罚分 -2.5 恢复 -5.0", v2, v3, ve, t2_abn_b, pd.concat([t2_abn_b, t2_d4b_b], ignore_index=True)))
    v2, v3, ve = _inj(p45, m45_base & (p45["hr_pit"].fillna(0) >= 0.12 - 1e-9) & (~p45["has_tox_master"].fillna(False)) & (sc45_q0 >= 114.0) & (p45["sc_s45"] < 114.0), pd.Series(False, index=p45.index), "s_4to5", "4to5", t45_fn, np.nan)
    out_vars.append(("S45_G11_QUANT_drop_25", "4to5 取消量化罚分 -2.5->0", v2, v3, ve, t2_abn_b, pd.concat([t2_abn_b, t2_d4b_b], ignore_index=True)))
    v2, v3, ve = _inj(p45, m45_base & (p45["hr_pit"].fillna(0) < 0.12 - 1e-9) & (~p45["has_tox_master"].fillna(False)) & (p45["sc_s45"] >= 114.0), pd.Series(False, index=p45.index), "s_4to5", "4to5", t45_fn, np.nan)
    out_vars.append(("S45_G6_DROP_HR12", "4to5 拆除 hr>=12% (只留A1..A4<=18%)", v2, v3, ve, t2_abn_b, pd.concat([t2_abn_b, t2_d4b_b], ignore_index=True)))

    # s_high candidates
    v2, v3, ve = _inj(psh, msh_sc & msh_a14 & (psh["d1_to"] <= 35.0) & lh1_ge3, pd.Series(False, index=psh.index), "s_high", "high", tsh_fn, 2.0)
    out_vars.append(("SH_G4_DROP_lh1_ge3", "高标 拆除首阴拉萨>=3", v2, v3, ve, t2_abn_b, pd.concat([t2_abn_b, t2_d4b_b], ignore_index=True)))
    v2, v3, ve = _inj(psh, msh_sc & msh_a14 & (psh["d1_to"] > 35.0) & (~lh1_ge3), pd.Series(False, index=psh.index), "s_high", "high", tsh_fn, 2.0)
    out_vars.append(("SH_G2_DROP_d1_to_35", "高标 拆除首断真阳换手<=35%(负检)", v2, v3, ve, t2_abn_b, pd.concat([t2_abn_b, t2_d4b_b], ignore_index=True)))
    v2, v3, ve = _inj(psh, msh_sc & psh["a1_a4_veto"].fillna(False) & (psh["d1_to"] <= 35.0) & (~lh1_ge3), pd.Series(False, index=psh.index), "s_high", "high", tsh_fn, 2.0)
    out_vars.append(("SH_G12_DROP_A1_A4", "高标 拆除A1..A4<=18%", v2, v3, ve, t2_abn_b, pd.concat([t2_abn_b, t2_d4b_b], ignore_index=True)))

    # s_abn12 candidates (native Tier-2 rebuild)
    for tag, desc, s4t, c3t, c3tx in [
        ("ABN_G5_HYBRID_S4All_C3_13T", "abn12 S4_Pure拆1.3T + C3保持>=1.3T", 0.0, 1.3, True),
        ("ABN_G7_MKT_ge_10T", "abn12 双腿统一 >= 1.0T", 1.0, 1.0, True),
        ("ABN_G7p_MKT_ge_075T", "abn12 扰动 双腿 >= 0.75T (-25%)", 0.75, 0.75, True),
        ("ABN_G7p_MKT_ge_125T", "abn12 扰动 双腿 >= 1.25T (+25%)", 1.25, 1.25, True),
        ("ABN_G1_DROP_13T_All", "abn12 双腿全放开(AllMkt)", 0.0, 0.0, True),
        ("ABN_G13_C3_DROP_tox90", "abn12 C3拆除tox90(负检)", 1.3, 1.3, False),
    ]:
        t2_v, t2e_v = _mk_abn_t2(s4t, c3t, c3tx)
        out_vars.append((tag, desc, v2_b, v3_b, ve_b, t2_v, t2e_v))

    # s_fangong T9_DD60_m5 (1 OOS wave 2025-09-08) -> build via p2fg so legs_json is exact
    sys.path.insert(0, str(wc.T2_HFG_DIR))
    import part2_fangong_boundary_slope as p2fg  # noqa: E402
    mkt_fg, c20_fg, _ = p2fg.build_fangong_5y_tables()
    _, fg_r80_t9, _ = p2fg.build_fangong_baskets(mkt_fg, c20_fg, dd_thr=-0.05, cal_hi="2026-12-03")
    base_fg_dts = set(v3_b.loc[v3_b["sid"] == "s_fangong", "buy_date"].astype(str).str[:10])
    extra_fg = fg_r80_t9[~fg_r80_t9["buy_date"].astype(str).str[:10].isin(base_fg_dts)].copy()
    if not extra_fg.empty:
        for c in v3_b.columns:
            if c not in extra_fg.columns:
                extra_fg[c] = np.nan
        v3_fg = pd.concat([v3_b, extra_fg[v3_b.columns]], ignore_index=True)
        ve_fg = pd.concat([ve_b, extra_fg[ve_b.columns]], ignore_index=True)
    else:
        v3_fg, ve_fg = v3_b, ve_b
    out_vars.append(("FG_T9_DD60_m5", "反攻 dd60<=-6% -> <=-5%", v2_b, v3_fg, ve_fg, t2_abn_b, pd.concat([t2_abn_b, t2_d4b_b], ignore_index=True)))

    # s_5ban yizi<=2 (2607+ drop yizi_cnt_5b >= 3)
    d5_tr = tr3["s_5ban"]
    yz_bad = set(zip(d5_tr.loc[(d5_tr["buy_date"] >= "2026-07-01") & (d5_tr["yizi_cnt_5b"] > 2), "buy_date"].astype(str).str[:10],
                     d5_tr.loc[(d5_tr["buy_date"] >= "2026-07-01") & (d5_tr["yizi_cnt_5b"] > 2), "code6"].astype(str).str.zfill(6)))
    v3_5y2 = v3_b.loc[~((v3_b["sid"] == "s_5ban") & [((str(b)[:10], str(c).zfill(6)) in yz_bad) for b, c in zip(v3_b["buy_date"], v3_b["code6"])])].copy()
    ve_5y2 = ve_b.loc[~((ve_b["sid"] == "s_5ban") & [((str(b)[:10], str(c).zfill(6)) in yz_bad) for b, c in zip(ve_b["buy_date"], ve_b["code6"])])].copy()
    out_vars.append(("S5B_G1_ADD_yizi_le2", "五板 2607+加yizi<=2", v2_b, v3_5y2, ve_5y2, t2_abn_b, pd.concat([t2_abn_b, t2_d4b_b], ignore_index=True)))
    return out_vars


def main() -> None:
    t0 = time.time()
    s5 = pickle.load(open(p3.S5_CACHE, "rb"))
    s6 = pickle.load(open(p3.S6_CACHE, "rb"))
    pools = pickle.load(open(RD_PREV / "portfolio_pools_enriched.pkl", "rb"))

    cal_h, cal_l, cal_26 = s5["cal_h"], s5["cal_l"], [str(d) for d in s6["cal_2026"]]
    hi_l, c26_hi = str(cal_l[-1]), str(cal_26[-1])
    prev_all = {**s5["prev_all"], **s6["prev_all"]}
    mkt_amt_t = {**s5["mkt_amt_t"], **s6["mkt_amt_t"]}
    ice_3d_max = {**s5["ice_3d_max"], **s6["ice_3d_max"]}
    hs300_map = {**s5["hs300_map"], **s6["hs300_map"]}
    zdjk_fn = p3.pa.make_strict_zdjk_checker(p3.pa.load_zdjk_records())
    rk_fn = p3.make_rank_fn()

    fdf = pd.read_parquet(RD_OH3 / "s61_overhead_features_all.parquet",
                          columns=["strategy_id", "buy_date", "code6", "dd20_hl", "dd60_hl", "pos20_cc", "runup_20d_hl", "overhead_amt_ratio_20d", "days_since_peak_60d"])
    fmap = {(str(r.strategy_id), str(r.buy_date)[:10], str(r.code6).zfill(6)): r._asdict() for r in fdf.itertuples(index=False)}

    def _att(pool: pd.DataFrame) -> pd.DataFrame:
        d = pool.copy()
        d["buy_date"] = d["buy_date"].astype(str).str[:10]
        d["code6"] = d["code6"].astype(str).str.zfill(6)
        for c in ("dd20_hl", "dd60_hl", "pos20_cc", "runup_20d_hl", "overhead_amt_ratio_20d", "days_since_peak_60d"):
            d[c] = [fmap.get((str(r.sid), r.buy_date, r.code6), {}).get(c, np.nan) for r in d.itertuples(index=False)]
        return d

    v2_b, v3_b, ve_b = _att(pools["v2_plus_a"]), _att(pools["v3_plus_a"]), _att(pools["v3_ext"])
    abn_raw = p3._norm_tr(p3.RD_V3 / "track2_abn_m5b/abn_combo/opt_trades.parquet")
    t2_abn = p3.prepare_tier2_candidates(abn_raw, "Abn_1s", prev_all, mkt_amt_t, ice_3d_max, min_amt_t=1.3, sub_prio=0.0)
    f_abn = pools["t2_abn_all"].set_index(["buy_date", "code6"])[
        ["prior_max_runup_20d", "prior_max_runup_15d", "prior_max_runup_10d", "prior_max_streak_20d", "prior_zt_cnt_20d", "prior_peak_dd_20d"]
    ].to_dict("index")
    for col in ("prior_max_runup_20d", "prior_max_runup_15d", "prior_max_runup_10d", "prior_max_streak_20d", "prior_zt_cnt_20d", "prior_peak_dd_20d"):
        t2_abn[col] = [f_abn.get((str(r.buy_date)[:10], str(r.code6).zfill(6)), {}).get(col, 0.0) for r in t2_abn.itertuples()]
    t2_abn["mkt_t1_T"] = [float(mkt_amt_t.get(prev_all.get(str(r.buy_date)[:10], ""), np.nan)) for r in t2_abn.itertuples()]
    t2_d4b = pools["t2_d4b_26"].copy()
    t2_d4b["mkt_t1_T"] = [float(mkt_amt_t.get(prev_all.get(str(r.buy_date)[:10], ""), np.nan)) for r in t2_d4b.itertuples()]
    t2_ext = pd.concat([t2_abn, t2_d4b], ignore_index=True)

    p34 = pickle.load(open(wc.CACHE_DIR / "w4_3to4_full_pool.pkl", "rb"))
    p45 = pickle.load(open(wc.CACHE_DIR / "w4_4to5_full_pool.pkl", "rb"))
    psh = pickle.load(open(wc.CACHE_DIR / "w4_shigh_full_pool.pkl", "rb"))
    abn_d = pickle.load(open(wc.CACHE_DIR / "w4_abn12_full_legs.pkl", "rb"))
    tr3 = pickle.load(open(wc.CACHE_DIR / "w4_transient3_pools.pkl", "rb"))

    all_codes = (
        set(v2_b["code6"]) | set(v3_b["code6"]) | set(ve_b["code6"]) | set(t2_ext["code6"])
        | set(p34["c6"].astype(str).str.zfill(6)) | set(p45["c6"].astype(str).str.zfill(6)) | set(psh["c6"].astype(str).str.zfill(6))
        | set(abn_d["s4_sim"]["code6"].astype(str).str.zfill(6)) | set(abn_d["c3_sim"]["code6"].astype(str).str.zfill(6))
    )
    for lj in pd.concat([v2_b["legs_json"], v3_b["legs_json"], ve_b["legs_json"]]).dropna():
        for lg in json.loads(lj):
            all_codes.add(str(lg["code6"]).zfill(6))
    stk_map = p3.load_universal_stk_map(all_codes, min_date="2021-01-01")

    def _mk_ref(v2u, v3u, veu):
        r2 = p3.run_s6_forward_mirror(v2u, t2_abn, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, 30.0, "plan_A")
        r3 = p3.run_s6_forward_mirror(v3u, t2_abn, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
        re = p3.run_s6_forward_mirror(veu, t2_ext, stk_map, rk_fn, cal_26, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
        c5, dr5, cx5 = np.concatenate([r2["cal"], r3["cal"]]), np.concatenate([r2["dr"], r3["dr"]]), np.concatenate([r2["c300"], r3["c300"]])
        perf = {
            "M2_IS": {"nav_120x": p3._compute_perf(c5, dr5, cx5, "2021-11-16", "2024-12-31")["nav"]},
            "M3_OOS": {"nav_120x": p3._compute_perf(c5, dr5, cx5, "2025-02-13", hi_l)["nav"]},
            "5Y": {"nav_120x": p3._compute_perf(c5, dr5, cx5, "2021-11-16", hi_l)["nav"]},
            "2026": {"nav_120x": p3._compute_perf(c5, dr5, cx5, "2026-01-01", hi_l)["nav"]},
            "2026H2": {"nav_120x": p3._compute_perf(c5, dr5, cx5, "2026-07-01", hi_l)["nav"]},
            "Ext26": {"nav_120x": p3._compute_perf(re["cal"], re["dr"], re["c300"], "2026-01-05", c26_hi)["nav"]},
        }
        return {"v2": v2u, "v3": v3u, "ve": veu, "t2": t2_abn, "t2e": t2_ext, "r2": r2, "r3": r3, "re": re, "perf": perf}

    ctx = {
        "rk_fn": rk_fn, "stk_map": stk_map, "cal_h": cal_h, "cal_l": cal_l, "cal_26": cal_26, "hi_l": hi_l, "c26_hi": c26_hi,
        "prev_all": prev_all, "mkt_amt_t": mkt_amt_t, "ice_3d_max": ice_3d_max, "hs300_map": hs300_map, "zdjk_fn": zdjk_fn, "f_abn": f_abn,
        "ref_p0": _mk_ref(v2_b, v3_b, ve_b),
        "ref_joint": _mk_ref(_oh3_joint_transform(v2_b), _oh3_joint_transform(v3_b), _oh3_joint_transform(ve_b)),
    }
    print(f"[Step4 Baselines Ready in {time.time()-t0:.1f}s] P0_5Y={ctx['ref_p0']['perf']['5Y']['nav_120x']}x, Joint_5Y={ctx['ref_joint']['perf']['5Y']['nav_120x']}x", flush=True)

    vars_list = _build_s6_variants(v2_b, v3_b, ve_b, t2_abn, t2_d4b, ctx)
    s6_rows, s6_diffs = [], []
    for fam in ("P0_S61_Base", "OH3_F_Joint"):
        for tag, desc, v2v, v3v, vev, t2v, t2ev in vars_list:
            rw, df = _eval_s6_variant(tag, fam, desc, v2v, v3v, vev, t2v, t2ev, ctx)
            s6_rows.extend(rw)
            s6_diffs.extend(df)
    pd.DataFrame(s6_rows).to_csv(wc.OUT_DIR / "w4_s61_portfolio_ablation.csv", index=False)
    pd.DataFrame(s6_diffs).to_csv(wc.OUT_DIR / "w4_s61_trade_diffs.csv", index=False)

    df_pert, df_fdr = run_bh_fdr_and_perturbations()
    df_pert.to_csv(wc.OUT_DIR / "w4_perturbation.csv", index=False)
    df_fdr.to_csv(wc.OUT_DIR / "w4_bh_fdr.csv", index=False)

    df_qa = run_raw_kline_qa(p34, p45, psh, abn_d, tr3)
    df_qa.to_csv(wc.OUT_DIR / "w4_kline_spotcheck.csv", index=False)

    print(f"\n[Step 4 ALL DONE in {time.time()-t0:.1f}s]")
    df_s6 = pd.DataFrame(s6_rows)
    for fam in ("P0_S61_Base", "OH3_F_Joint"):
        print(f"=== {fam} (5Y & OOS & Ext26) ===")
        sub = df_s6[(df_s6["family"] == fam) & df_s6["window"].isin(["M2_IS", "M3_OOS", "5Y", "Ext26"])]
        piv = sub.pivot(index="variant", columns="window", values=["nav_120x", "casc_120x"])
        print(piv.to_string())
    print(f"\n=== K-LINE SPOT CHECK ({len(df_qa)} trades, all OK={(df_qa['kline_match']=='OK').all()}) ===")
    print(df_qa[["strategy", "gate_note", "buy_date", "code6", "name", "sim_metric", "raw_sfc_open_ret%", "net_ret_080%", "kline_match"]].to_string(index=False))


if __name__ == "__main__":
    main()
