#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_run_all_modules.py
Master empirical audit runner for V3.2 midday extension (Modules 1, 2, 3, and 4).
Zero-lookahead, strictly read-only on production files, Peak RSS < 1800 MB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v32_midday_extension_audit_20261202")
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _midday_helpers as mh  # noqa: E402
import _audit_suite as asu  # noqa: E402
import _midday_report as mr  # noqa: E402
import _midday_sim as ms  # noqa: E402
import _p6_common as p6  # noqa: E402
import _v32_sim_engine as vs  # noqa: E402
import run_s4_s5_rescue as r0  # noqa: E402


def _mode_lbl(md: str) -> str:
    return "Mode_B" if md == "PURE_TIME_NO_SL" else "Mode_A"


def _compute_coverage_and_ratio_stats(bars_df: pd.DataFrame, sigs_df: pd.DataFrame, ctx: dict, base_runs: dict) -> dict:
    """Audit real 30m coverage across M1/M2/M3 and empirical amt_am / amt_day ratios."""
    mf = pd.read_parquet(OUT_DIR / "fetch_manifest.parquet")
    have_keys = set(zip(bars_df["code"].astype(str), bars_df["date"].astype(str)))

    def _cov(df_pairs: set[tuple[str, str]]) -> tuple[int, int, float]:
        tot = len(df_pairs)
        hit = len(df_pairs & have_keys)
        return hit, tot, round(hit / max(tot, 1) * 100.0, 2)

    m1_pairs = set(zip(mf[mf["s1"] | mf["s2"] | mf["s3"] | mf["s4"]]["code"].astype(str), mf[mf["s1"] | mf["s2"] | mf["s3"] | mf["s4"]]["date"].astype(str)))
    m2_pairs = set(zip(mf[mf["m2"]]["code"].astype(str), mf[mf["m2"]]["date"].astype(str)))
    m3_pairs = set(zip(mf[mf["m3"]]["code"].astype(str), mf[mf["m3"]]["date"].astype(str)))
    _, _, m1_pct = _cov(m1_pairs)
    _, _, m2_pct = _cov(m2_pairs)
    _, _, m3_pct = _cov(m3_pairs)

    # Check V32_MERGE Mode B & Mode A exact holding days coverage (t in ent_t+1 .. ex_t)
    env = ctx["env"]
    def _hold_cov(tr_df: pd.DataFrame) -> float:
        p_set = set()
        for rw in tr_df.itertuples(index=False):
            c6 = str(rw.ticker).split(".")[0]
            end_d = int(rw.ex_t) + 1 if str(rw.exit_reason) == "HOLDING_OPEN_EOD" else int(rw.ex_t)
            for ti in range(int(rw.ent_t) + 1, end_d):
                p_set.add((c6, str(env.dates[ti])))
        return _cov(p_set)[2]

    m3_b_pct = _hold_cov(base_runs[("V32_MERGE", "PURE_TIME_NO_SL")][0]["trades"])
    m3_a_pct = _hold_cov(base_runs[("V32_MERGE", "PEAK_IN_WINDOW")][0]["trades"])

    # Empirical amt_am / amt_day on normal non-sealed bars (exclude bars where o_1300 == c_1500 & amt_pm < 0.05*amt_day or n_pm==0)
    b_sub = bars_df[(bars_df["amt_day"] > 0) & (bars_df["amt_am"] > 0) & (bars_df["n_am_bars"] >= 3) & (bars_df["n_pm_bars"] >= 3)].copy()
    b_sub["am_rat"] = b_sub["amt_am"] / b_sub["amt_day"]
    non_seal = b_sub[(b_sub["amt_am"] < 0.92 * b_sub["amt_day"]) & (b_sub["amt_am"] > 0.08 * b_sub["amt_day"])]["am_rat"]

    is_loc = bars_df["source"].astype(str).str.startswith("local_")
    return {
        "total_rows": int(len(bars_df)),
        "local_5m_rows": int(is_loc.sum()),
        "baostock_rows": int((~is_loc).sum()),
        "m1_ub_pct": m1_pct, "m2_d1_pct": m2_pct, "m3_hold_pct": m3_pct,
        "m3_v32b_pct": m3_b_pct, "m3_v32a_pct": m3_a_pct,
        "non_sealed_n": int(len(non_seal)),
        "non_sealed_am_ratio_med": round(float(non_seal.median()), 4),
        "non_sealed_am_ratio_mean": round(float(non_seal.mean()), 4),
        "non_sealed_am_ratio_p25": round(float(non_seal.quantile(0.25)), 4),
        "non_sealed_am_ratio_p75": round(float(non_seal.quantile(0.75)), 4),
    }


def _audit_m2_missed_trades(base_b_tr: pd.DataFrame, m2_noon_tr: pd.DataFrame, ctx: dict, intraday: dict) -> dict:
    """Audit exact missed trades and top-10 winners due to 13:00 sealed limit-up & gap cap."""
    env = ctx["env"]
    tk2m = {str(tk): m for m, tk in enumerate(env.tickers)}
    d2t = {str(d): t for t, d in enumerate(env.dates)}
    noon_keys = set(zip(m2_noon_tr["signal_date"].astype(str), m2_noon_tr["ticker"].astype(str)))

    unbuyable_cnt = 0
    gap_cap_cnt = 0
    missed_rows = []
    for rw in base_b_tr.itertuples(index=False):
        key = (str(rw.signal_date), str(rw.ticker))
        t_e = d2t.get(str(rw.entry_date), -1)
        m_i = tk2m.get(str(rw.ticker), -1)
        bar = intraday.get((t_e, m_i)) if (t_e >= 0 and m_i >= 0) else None
        is_unbuy = bool(bar is None or not bar.get("buyable_1300", False))
        is_gcap = False
        if bar is not None and not is_unbuy and np.isfinite(bar.get("adj_o_1300", np.nan)):
            pac = float(env.pac[t_e, m_i])
            ref = pac if (np.isfinite(pac) and pac > 0) else float(env.ac_ff[t_e - 1, m_i])
            gap13 = float(bar["adj_o_1300"]) / ref - 1.0 if ref > 0 else 0.0
            r20v = float(env.r20[int(rw.sig_t), m_i]) if np.isfinite(env.r20[int(rw.sig_t), m_i]) else 0.0
            is_gcap = bool(gap13 > 0.08 or (r20v > 0.0 and gap13 > 0.05))
        if is_unbuy:
            unbuyable_cnt += 1
        elif is_gcap:
            gap_cap_cnt += 1
        if key not in noon_keys:
            missed_rows.append({
                "signal_date": str(rw.signal_date), "ticker": str(rw.ticker), "strat": str(rw.orig_strat),
                "base_ret_pct": float(rw.ret_pct), "unbuyable_1300": is_unbuy, "gap_cap_1300": is_gcap,
            })

    top10_base = base_b_tr.sort_values("ret_pct", ascending=False).head(10)
    top10_keys = set(zip(top10_base["signal_date"].astype(str), top10_base["ticker"].astype(str)))
    top10_missed = [r for r in missed_rows if (r["signal_date"], r["ticker"]) in top10_keys]
    return {
        "base_total_trades": int(len(base_b_tr)),
        "noon_total_trades": int(len(m2_noon_tr)),
        "unbuyable_1300_events": int(unbuyable_cnt),
        "gap_cap_1300_events": int(gap_cap_cnt),
        "top10_missed_count": int(len(top10_missed)),
        "top10_missed_details": top10_missed,
        "missed_sample": sorted(missed_rows, key=lambda x: -x["base_ret_pct"])[:15],
    }


def main() -> None:
    t0 = time.time()
    bars_df = pd.read_parquet(OUT_DIR / "cache_30m_bars.parquet")
    mac_df = pd.read_parquet(OUT_DIR / "macro_1130_states.parquet")
    sigs_df = pd.read_parquet(OUT_DIR / "signals_1130.parquet")
    mdiag = json.loads((OUT_DIR / "macro_1130_diag.json").read_text(encoding="utf-8"))

    ctx = vs.load_v32_context(r0.NF_FULL, mh.BD_FULL)
    assert np.array_equal(mac_df["date"].astype(str).to_numpy(), ctx["env"].dates.astype(str)), "macro_1130 date mismatch"
    ext_n = mh.extend_ctx_for_midday_signals(ctx, sigs_df, r0.NF_FULL)
    print(f"[Step3] Extended ctx with {ext_n} non-bundle FP tickers | M={ctx['env'].M} | RSS={vs.peak_rss_mb()} MB", flush=True)

    intraday = ms.build_intraday_lookup(ctx, bars_df, nf_dir=r0.NF_FULL)
    amt20_yi = mh.build_env_amt20_yi(ctx["env"], r0.NF_FULL)
    c3_r_1130 = (mac_df["c3_1130"] / mac_df["c3_lag1"] - 1.0).to_numpy(np.float64)
    print(f"[Step3] Intraday lookup keys={len(intraday)} | RSS={vs.peak_rss_mb()} MB", flush=True)

    # ======================== 0. BASELINES (ALL 5 SETS x BOTH MODES) ========================
    base_runs: dict[tuple[str, str], tuple[dict, dict]] = {}
    for gnm, sp in mh.STRAT_SETS:
        for md in ("PURE_TIME_NO_SL", "PEAK_IN_WINDOW"):
            b_ref = base_runs.get(("V32_MERGE", md), (None, None))[0] if gnm == "V32_MERGE" else None
            r_b, e_b = ms.sim_midday_v32(
                ctx, intraday=intraday, strat_spec=sp, mode=md, arbiter_mode="P_S1_S3_S2_S4",
                yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip", base_res=b_ref,
            )
            base_runs[(gnm, md)] = (r_b, e_b)

    v32_b_res, v32_b_ev = base_runs[("V32_MERGE", "PURE_TIME_NO_SL")]
    v32_a_res, v32_a_ev = base_runs[("V32_MERGE", "PEAK_IN_WINDOW")]
    print(
        f"[Step3 Baseline] V32_MERGE B: IS={v32_b_ev['IS']['mult']} OOS={v32_b_ev['OOS']['mult']} 5Y={v32_b_ev['5Y']['mult']} (MDD={v32_b_ev['5Y']['mdd_pct']}%) | "
        f"A: 5Y={v32_a_ev['5Y']['mult']}", flush=True,
    )

    cov_stats = _compute_coverage_and_ratio_stats(bars_df, sigs_df, ctx, base_runs)
    del bars_df
    gc.collect()

    # ======================== MODULE 1: RADAR & D0 13:00 ========================
    eod_sets = mh.load_eod_signal_sets(ctx)
    radar_rows, fp_rows = [], []
    for fr in (0.55, 0.50, 0.60):
        r_r, f_r = mh.eval_radar_precision_recall(ctx, sigs_df, mac_df, intraday, eod_sets, am_frac=fr)
        radar_rows.extend(r_r)
        fp_rows.extend(f_r)
    df_radar = pd.DataFrame(radar_rows)

    sigs_055, tags_055 = mh.build_sigs_override_from_1130(ctx, sigs_df, am_frac=0.55)
    sigs_050, tags_050 = mh.build_sigs_override_from_1130(ctx, sigs_df, am_frac=0.50)
    sigs_060, tags_060 = mh.build_sigs_override_from_1130(ctx, sigs_df, am_frac=0.60)
    sigs_045, tags_045 = mh.build_sigs_override_from_1130(ctx, sigs_df, am_frac=0.45)
    sigs_065, tags_065 = mh.build_sigs_override_from_1130(ctx, sigs_df, am_frac=0.65)
    sigs_pri, tags_pri = mh.build_sigs_override_from_1130(ctx, sigs_df, am_frac=0.55, macro_df=mac_df, macro_mode="PRIOR_FROZEN")
    sigs_ora, tags_ora = mh.build_sigs_override_from_1130(ctx, sigs_df, am_frac=0.55, macro_df=mac_df, macro_mode="EOD_ORACLE")

    m1_rows = []
    m1_runs: dict[str, tuple[dict, dict]] = {}
    for gnm, sp in mh.STRAT_SETS:
        for md in ("PURE_TIME_NO_SL", "PEAK_IN_WINDOW"):
            b_r, b_e = base_runs[(gnm, md)]
            m1_rows.append(vs.flatten_metrics_row(gnm, "M1_BASE_D1_0925", _mode_lbl(md), b_e))
            for cfg_nm, so, to, gcap in [
                ("M1_D0_1300_F055", sigs_055, tags_055, True),
                ("M1_D0_1300_F050", sigs_050, tags_050, True),
                ("M1_D0_1300_F060", sigs_060, tags_060, True),
                ("M1_D0_1300_F055_NOGAP", sigs_055, tags_055, False),
                ("M1_D0_1300_PRIOR_MAC", sigs_pri, tags_pri, True),
                ("M1_D0_1300_ORACLE_MAC", sigs_ora, tags_ora, True),
            ]:
                if gnm != "V32_MERGE" and cfg_nm != "M1_D0_1300_F055":
                    continue
                rr, ee = ms.sim_midday_v32(
                    ctx, intraday=intraday, strat_spec=sp, mode=md, arbiter_mode="P_S1_S3_S2_S4",
                    yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip",
                    sigs_override=so, v3_tags_override=to, entry_mode="D0_1300", d0_apply_gap_cap=gcap,
                    base_res=b_r,
                )
                m1_rows.append(vs.flatten_metrics_row(gnm, cfg_nm, _mode_lbl(md), ee, {"skipped_unbuyable_1300": rr["skipped_unbuyable_1300"]}))
                if gnm == "V32_MERGE":
                    m1_runs[f"{cfg_nm}__{_mode_lbl(md)}"] = (rr, ee)
    df_m1 = pd.DataFrame(m1_rows)
    print(f"[Step3] Module 1 done | D0_1300_F055 B 5Y={m1_runs['M1_D0_1300_F055__Mode_B'][1]['5Y']['mult']}x", flush=True)

    # ======================== MODULE 2: DELAYED D1 13:00 ========================
    m2_specs = [
        ("M2_BASE_D1_0925", "D1_0925", True),
        ("M2_NOON_ALL", "D1_1300", True),
        ("M2_NOON_ALL_NOGAP", "D1_1300", False),
        ("M2_COND_GAP2", "D1_COND_GAP2", True),
        ("M2_COND_GAP0", "D1_COND_GAP0", True),
        ("M2_COND_DIP3", "D1_COND_PB3", True),
    ]
    m2_rows = []
    m2_runs: dict[str, tuple[dict, dict]] = {}
    for gnm, sp in mh.STRAT_SETS:
        for md in ("PURE_TIME_NO_SL", "PEAK_IN_WINDOW"):
            b_r, b_e = base_runs[(gnm, md)]
            for cfg_nm, em, gcap in m2_specs:
                if cfg_nm == "M2_BASE_D1_0925":
                    rr, ee = b_r, b_e
                else:
                    rr, ee = ms.sim_midday_v32(
                        ctx, intraday=intraday, strat_spec=sp, mode=md, arbiter_mode="P_S1_S3_S2_S4",
                        yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip",
                        entry_mode=em, d1_apply_gap_cap=gcap, base_res=b_r,
                    )
                m2_rows.append(vs.flatten_metrics_row(gnm, cfg_nm, _mode_lbl(md), ee, {"skipped_unbuyable_1300": rr["skipped_unbuyable_1300"]}))
                if gnm == "V32_MERGE":
                    m2_runs[f"{cfg_nm}__{_mode_lbl(md)}"] = (rr, ee)
    df_m2 = pd.DataFrame(m2_rows)
    m2_missed_aud = _audit_m2_missed_trades(v32_b_res["trades"], m2_runs["M2_NOON_ALL__Mode_B"][0]["trades"], ctx, intraday)
    print(f"[Step3] Module 2 done | D1_1300 B 5Y={m2_runs['M2_NOON_ALL__Mode_B'][1]['5Y']['mult']}x | COND_GAP2 B 5Y={m2_runs['M2_COND_GAP2__Mode_B'][1]['5Y']['mult']}x", flush=True)

    # ======================== MODULE 3: HOLDING 11:30 EXITS & WARNINGS ========================
    env = ctx["env"]
    pf_6_3 = mh.make_peak_fade_fn(env, amt20_yi, surge_thr=0.06, fade_thr=0.03, vol_mult=1.5)
    pf_7_4 = mh.make_peak_fade_fn(env, amt20_yi, surge_thr=0.07, fade_thr=0.04, vol_mult=1.5)
    pf_6_3_nv = mh.make_peak_fade_fn(env, amt20_yi, surge_thr=0.06, fade_thr=0.03, vol_mult=0.0)
    bk_m4 = mh.make_breakdown_fn(env, amt20_yi, c3_r_1130, drop_thr=-0.04, vol_mult=1.2, req_below_prev_low=True)
    bk_m5 = mh.make_breakdown_fn(env, amt20_yi, c3_r_1130, drop_thr=-0.05, vol_mult=1.2, req_below_prev_low=True)
    bk_m5_nv = mh.make_breakdown_fn(env, amt20_yi, c3_r_1130, drop_thr=-0.05, vol_mult=0.0, req_below_prev_low=False)
    bk_idx15 = mh.make_breakdown_fn(env, amt20_yi, c3_r_1130, drop_thr=0.0, idx_drop_thr=-0.015)
    bk_idx20 = mh.make_breakdown_fn(env, amt20_yi, c3_r_1130, drop_thr=0.0, idx_drop_thr=-0.020)

    m3_specs = [
        ("M3_BASE_EXIT", "BASE", None),
        ("M3_EXPIRY_SAME1300", "EXPIRY_NOON_SAME", None),
        ("M3_EXPIRY_NEXT1300", "EXPIRY_NOON_NEXT", None),
        ("M3_PEAK_FADE_6_3", "BASE", pf_6_3),
        ("M3_PEAK_FADE_7_4", "BASE", pf_7_4),
        ("M3_PEAK_FADE_6_3_NOVOL", "BASE", pf_6_3_nv),
        ("M3_BRK_M4", "BASE", bk_m4),
        ("M3_BRK_M5", "BASE", bk_m5),
        ("M3_BRK_M5_NOVOL", "BASE", bk_m5_nv),
        ("M3_IDX_DROP_15", "BASE", bk_idx15),
        ("M3_IDX_DROP_20", "BASE", bk_idx20),
    ]
    m3_rows = []
    m3_runs: dict[str, tuple[dict, dict]] = {}
    for gnm, sp in mh.STRAT_SETS:
        for md in ("PURE_TIME_NO_SL", "PEAK_IN_WINDOW"):
            b_r, b_e = base_runs[(gnm, md)]
            for cfg_nm, nem, efn in m3_specs:
                if cfg_nm == "M3_BASE_EXIT":
                    rr, ee = b_r, b_e
                else:
                    rr, ee = ms.sim_midday_v32(
                        ctx, intraday=intraday, strat_spec=sp, mode=md, arbiter_mode="P_S1_S3_S2_S4",
                        yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip",
                        noon_exit_mode=nem, midday_exit_fn=efn, base_res=b_r,
                    )
                m3_rows.append(vs.flatten_metrics_row(gnm, cfg_nm, _mode_lbl(md), ee, {"skipped_unsellable_1300": rr["skipped_unsellable_1300"]}))
                if gnm == "V32_MERGE":
                    m3_runs[f"{cfg_nm}__{_mode_lbl(md)}"] = (rr, ee)
    df_m3 = pd.DataFrame(m3_rows)

    warn_only_rows = []
    for base_lbl, tr_df in [("V32_BASE_Mode_B", v32_b_res["trades"]), ("V32_BASE_Mode_A", v32_a_res["trades"])]:
        for tag_nm, pfn in [
            ("PEAK_FADE_6_3", pf_6_3), ("PEAK_FADE_7_4", pf_7_4),
            ("BRK_M4", bk_m4), ("BRK_M5", bk_m5), ("IDX_DROP_15", bk_idx15),
        ]:
            warn_only_rows.append(mh.eval_warning_only_outcomes(env, tr_df, intraday, pfn, base_lbl, tag_nm))
    print(f"[Step3] Module 3 done | PEAK_FADE_6_3 B 5Y={m3_runs['M3_PEAK_FADE_6_3__Mode_B'][1]['5Y']['mult']}x | BRK_M4 B 5Y={m3_runs['M3_BRK_M4__Mode_B'][1]['5Y']['mult']}x", flush=True)

    # ======================== MODULE 4: GATES, STRESS, NEIGHBORHOOD, ROBUSTNESS, TRUNC, KLINE ========================
    b_is, b_oos, b_5y = v32_b_ev["IS"]["mult"], v32_b_ev["OOS"]["mult"], v32_b_ev["5Y"]["mult"]
    b_is_ex3, b_5y_ex3 = v32_b_ev["IS"]["ex_top3_mult"], v32_b_ev["5Y"]["ex_top3_mult"]
    b_mdd_5y = v32_b_ev["5Y"]["mdd_pct"]
    b_a_5y = v32_a_ev["5Y"]["mult"]

    # Map every audited V32_MERGE midday config to its sim kwargs for stress/gate/robustness checks
    v32_cfgs = [
        ("Module1", "M1_D0_1300_F055", {"entry_mode": "D0_1300", "sigs_override": sigs_055, "v3_tags_override": tags_055}),
        ("Module1", "M1_D0_1300_F050", {"entry_mode": "D0_1300", "sigs_override": sigs_050, "v3_tags_override": tags_050}),
        ("Module1", "M1_D0_1300_F060", {"entry_mode": "D0_1300", "sigs_override": sigs_060, "v3_tags_override": tags_060}),
        ("Module1", "M1_D0_1300_F055_NOGAP", {"entry_mode": "D0_1300", "sigs_override": sigs_055, "v3_tags_override": tags_055, "d0_apply_gap_cap": False}),
        ("Module2", "M2_NOON_ALL", {"entry_mode": "D1_1300"}),
        ("Module2", "M2_NOON_ALL_NOGAP", {"entry_mode": "D1_1300", "d1_apply_gap_cap": False}),
        ("Module2", "M2_COND_GAP2", {"entry_mode": "D1_COND_GAP2"}),
        ("Module2", "M2_COND_GAP0", {"entry_mode": "D1_COND_GAP0"}),
        ("Module2", "M2_COND_DIP3", {"entry_mode": "D1_COND_PB3"}),
        ("Module3", "M3_EXPIRY_SAME1300", {"noon_exit_mode": "EXPIRY_NOON_SAME"}),
        ("Module3", "M3_EXPIRY_NEXT1300", {"noon_exit_mode": "EXPIRY_NOON_NEXT"}),
        ("Module3", "M3_PEAK_FADE_6_3", {"midday_exit_fn": pf_6_3}),
        ("Module3", "M3_PEAK_FADE_7_4", {"midday_exit_fn": pf_7_4}),
        ("Module3", "M3_BRK_M4", {"midday_exit_fn": bk_m4}),
        ("Module3", "M3_BRK_M5", {"midday_exit_fn": bk_m5}),
        ("Module3", "M3_IDX_DROP_15", {"midday_exit_fn": bk_idx15}),
    ]

    gate_rows = []
    all_runs_ref = {**m1_runs, **m2_runs, **m3_runs}
    for src, nm, kw in v32_cfgs:
        rb, eb = all_runs_ref[f"{nm}__Mode_B"]
        ra, ea = all_runs_ref[f"{nm}__Mode_A"]
        g1 = bool(eb["IS"]["mult"] > b_is and eb["OOS"]["mult"] > b_oos)
        g3 = bool(eb["IS"]["ex_top3_mult"] >= b_is_ex3 and eb["5Y"]["ex_top3_mult"] >= b_5y_ex3)
        mdd_ok = bool(eb["5Y"]["mdd_pct"] >= b_mdd_5y - 5.0)
        ma_ok = bool(ea["5Y"]["mult"] >= 0.5 * b_a_5y)
        gate_rows.append({
            "source": src, "config": nm,
            "IS_B": eb["IS"]["mult"], "OOS_B": eb["OOS"]["mult"],
            "5Y_B": eb["5Y"]["mult"], "5Y_ex3_B": eb["5Y"]["ex_top3_mult"],
            "5Y_mdd_B": eb["5Y"]["mdd_pct"], "5Y_A": ea["5Y"]["mult"],
            "pass_G1_ISOOS": g1, "pass_G3_ex3": g3, "pass_MDD": mdd_ok, "pass_ModeA": ma_ok,
            "pass_all_gates": bool(g1 and g3 and mdd_ok and ma_ok),
        })
    df_m4_gates = pd.DataFrame(gate_rows)

    # Friction stress (30/50/80/120 bps) on V32_BASE + key representatives + all G1 passers
    stress_names = {"M1_D0_1300_F055", "M2_NOON_ALL", "M2_COND_GAP2", "M2_COND_GAP0", "M3_EXPIRY_SAME1300", "M3_EXPIRY_NEXT1300", "M3_PEAK_FADE_6_3", "M3_BRK_M4"}
    for rw in gate_rows:
        if rw["pass_G1_ISOOS"]:
            stress_names.add(rw["config"])
    stress_targets = [("V32_BASE", {})] + [(nm, kw) for _, nm, kw in v32_cfgs if nm in stress_names]

    rng = np.random.default_rng(20261202)
    fric_rows = []
    robust_map = {}
    for nm, kw in stress_targets:
        for bps in (30, 50, 80, 120):
            rb_s, eb_s = ms.sim_midday_v32(
                ctx, intraday=intraday, strat_spec=vs.V32_SPEC, mode="PURE_TIME_NO_SL",
                arbiter_mode="P_S1_S3_S2_S4", rt_bps=bps, yield_rule="R2",
                s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip", base_res=v32_b_res, **kw,
            )
            fric_rows.append({
                "config": nm, "rt_bps": bps,
                "IS_B": eb_s["IS"]["mult"], "OOS_B": eb_s["OOS"]["mult"],
                "5Y_B": eb_s["5Y"]["mult"], "5Y_ex3_B": eb_s["5Y"]["ex_top3_mult"],
                "5Y_mdd_B": eb_s["5Y"]["mdd_pct"],
            })
            if bps == 30:
                robust_map[nm] = asu._small_sample_robustness(rb_s["trades"], rng)
    df_fric = pd.DataFrame(fric_rows)

    # Gate 2 Neighborhood grids
    neigh_rows = []
    def _add_n(cand_lbl: str, p_lbl: str, **kw) -> None:
        _, en = ms.sim_midday_v32(
            ctx, intraday=intraday, strat_spec=vs.V32_SPEC, mode="PURE_TIME_NO_SL",
            arbiter_mode="P_S1_S3_S2_S4", rt_bps=30, yield_rule="R2",
            s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip", base_res=v32_b_res, **kw,
        )
        neigh_rows.append({
            "cand": cand_lbl, "param_point": p_lbl,
            "IS_B": en["IS"]["mult"], "OOS_B": en["OOS"]["mult"],
            "5Y_B": en["5Y"]["mult"], "5Y_ex3_B": en["5Y"]["ex_top3_mult"], "5Y_mdd_B": en["5Y"]["mdd_pct"],
        })

    for fr_lbl, so, to in [("0.45", sigs_045, tags_045), ("0.50", sigs_050, tags_050), ("0.55", sigs_055, tags_055), ("0.60", sigs_060, tags_060), ("0.65", sigs_065, tags_065)]:
        _add_n("M1_D0_am_frac", f"am_frac={fr_lbl}", entry_mode="D0_1300", sigs_override=so, v3_tags_override=to)
    for em_lbl, em in [("gap>0%", "D1_COND_GAP0"), ("gap>+2%", "D1_COND_GAP2"), ("all_D1_1300", "D1_1300"), ("dip<+3%", "D1_COND_PB3")]:
        _add_n("M2_D1_cond_grid", em_lbl, entry_mode=em)
    for s_t, f_t in [(0.05, 0.03), (0.06, 0.03), (0.07, 0.03), (0.07, 0.04), (0.08, 0.04)]:
        _add_n("M3_PEAK_FADE_grid", f"surge>={int(s_t*100)}%_fade>={int(f_t*100)}%", midday_exit_fn=mh.make_peak_fade_fn(env, amt20_yi, s_t, f_t, 1.5))
    for d_t in (-0.03, -0.04, -0.05, -0.06):
        _add_n("M3_BRK_grid", f"drop<={int(d_t*100)}%", midday_exit_fn=mh.make_breakdown_fn(env, amt20_yi, c3_r_1130, drop_thr=d_t, vol_mult=1.2, req_below_prev_low=True))
    df_neigh = pd.DataFrame(neigh_rows)

    # Hard Audit 1: 2024/12/31 Physical Truncation Zero-Error Proof
    import step3_trunc_worker as tw
    trunc_raw = subprocess.check_output([sys.executable, str(OUT_DIR / "step3_trunc_worker.py")], text=True)
    tr_data = json.loads(trunc_raw.strip().splitlines()[-1])
    is_mask = env.dates <= tw.CUTOFF
    full_trunc_map = tw.run_trunc_cfgs(ctx, intraday, amt20_yi, c3_r_1130, sigs_055=sigs_055, tags_055=tags_055, max_entry_t=tr_data["T_tr"] - 1)
    max_ret_diff = 0.0
    trade_mm = 0
    trunc_per_cfg = {}
    for cfg_k, full_r in full_trunc_map.items():
        fr = np.array(full_r["daily_ret"][is_mask], dtype=np.float64)
        tr_r = np.array(tr_data["daily_ret"][cfg_k], dtype=np.float64)
        d = float(np.max(np.abs(fr - tr_r))) if len(fr) == len(tr_r) else 999.0
        max_ret_diff = max(max_ret_diff, d)
        ft = full_r["trades"]
        f_closed = [
            (str(r.signal_date), str(r.entry_date), str(r.exit_date), str(r.ticker), round(float(r.ret), 6))
            for r in ft[(ft["exit_date"] <= tw.CUTOFF) & (ft["exit_reason"] != "HOLDING_OPEN_EOD")].itertuples(index=False)
        ] if not ft.empty else []
        t_closed = [tuple(x) for x in tr_data["closed_trades"][cfg_k]]
        tm = int(f_closed != t_closed)
        trade_mm += tm
        trunc_per_cfg[cfg_k] = {"daily_ret_max_abs_diff": round(d, 10), "closed_trade_mismatch": tm}
    trunc_aud = {
        "trunc_days": int(is_mask.sum()), "trunc_worker_rss_mb": tr_data["rss_mb"],
        "max_daily_ret_abs_diff": round(max_ret_diff, 10), "trade_mismatches": trade_mm,
        "per_cfg": trunc_per_cfg, "passed": bool(max_ret_diff < 1e-10 and trade_mm == 0),
    }

    # Hard Audit 2: K-line + 30m ratio reconciliation
    kl_list = [v32_b_res["trades"], m1_runs["M1_D0_1300_F055__Mode_B"][0]["trades"], m2_runs["M2_NOON_ALL__Mode_B"][0]["trades"], m3_runs["M3_EXPIRY_SAME1300__Mode_B"][0]["trades"], m3_runs["M3_PEAK_FADE_6_3__Mode_B"][0]["trades"]]
    kl_aud = mh.reconcile_midday_kline(kl_list, intraday, ctx)

    # Objective Data-Driven Verdicts
    r055 = df_radar[np.isclose(df_radar["am_frac"], 0.55)]
    mean_prec = round(float((r055["tp"].sum() / max(r055["n_1130"].sum(), 1)) * 100.0), 1)
    mean_rec = round(float((r055["tp"].sum() / max(r055["n_eod"].sum(), 1)) * 100.0), 1)

    m1_g = df_m4_gates[df_m4_gates["source"] == "Module1"]
    m2_g = df_m4_gates[df_m4_gates["source"] == "Module2"]
    m3_g = df_m4_gates[df_m4_gates["source"] == "Module3"]

    def _verdict_entry(df_sub: pd.DataFrame, lbl: str) -> dict:
        passed_all = df_sub[df_sub["pass_all_gates"]]
        passed_g1 = df_sub[df_sub["pass_G1_ISOOS"]]
        best = df_sub.sort_values("5Y_B", ascending=False).iloc[0]
        if not passed_all.empty:
            top = passed_all.sort_values("5Y_B", ascending=False).iloc[0]
            return {"decision": "GO", "best_config": str(top["config"]), "reason": f"{top['config']} 通过全部硬门禁（IS {top['IS_B']}x / OOS {top['OOS_B']}x / 5Y {top['5Y_B']}x，剔前3 {top['5Y_ex3_B']}x）。"}
        if not passed_g1.empty:
            top = passed_g1.sort_values("5Y_B", ascending=False).iloc[0]
            return {"decision": "HOLD_OR_NO_GO", "best_config": str(top["config"]), "reason": f"仅过G1未过全门：{top['config']}（IS {top['IS_B']}x / OOS {top['OOS_B']}x / 5Y {top['5Y_B']}x / 剔前3 {top['5Y_ex3_B']}x）。"}
        return {"decision": "NO_GO", "best_config": str(best["config"]), "reason": f"0 项通过 IS 与 OOS 双期基准（{lbl}最高 5Y 仅 {best['5Y_B']}x，IS {best['IS_B']}x / OOS {best['OOS_B']}x，低于基准 {b_is}x / {b_oos}x / {b_5y}x）。"}

    d0_best = m1_g.sort_values("5Y_B", ascending=False).iloc[0]
    radar_dec = "GO (仅作盘前预警雷达，不作为机械 D0 买入触发器)" if d0_best["5Y_B"] < b_5y else "GO (雷达与 D0 均有正增量)"
    if mean_prec < 50.0:
        radar_dec = "HOLD (假阳性偏高，仅作参考看板)"

    summary = {
        "meta": {"elapsed_sec": round(time.time() - t0, 1), "peak_rss_mb": vs.peak_rss_mb()},
        "baseline": {"IS_B": b_is, "OOS_B": b_oos, "5Y_B": b_5y, "5Y_ex3_B": b_5y_ex3, "5Y_mdd_B": b_mdd_5y, "5Y_A": b_a_5y},
        "coverage": cov_stats,
        "macro_diag": mdiag,
        "m2_missed_audit": m2_missed_aud,
        "m3_warning_only": warn_only_rows,
        "robustness": robust_map,
        "audits": {"truncation_20241231": trunc_aud, "kline_reconcile": kl_aud},
        "verdicts": {
            "radar": {"decision": radar_dec, "precision_055_pct": mean_prec, "recall_055_pct": mean_rec, "reason": f"0.55外推总精确率 {mean_prec}% / 召回率 {mean_rec}%；以之机械 D0 13:00 提前买最高仅 IS {d0_best['IS_B']}x / OOS {d0_best['OOS_B']}x / 5Y {d0_best['5Y_B']}x，显著低于基准 {b_is}x / {b_oos}x / {b_5y}x。" if d0_best["5Y_B"] < b_5y else f"0.55外推总精确率 {mean_prec}% / 召回率 {mean_rec}%；D0 13:00 提前买 5Y 达 {d0_best['5Y_B']}x。"},
            "entry": _verdict_entry(pd.concat([m1_g, m2_g], ignore_index=True), "M1+M2"),
            "holding": _verdict_entry(m3_g, "M3"),
        },
    }

    df_radar.to_csv(OUT_DIR / "module1_radar.csv", index=False)
    df_m1.to_csv(OUT_DIR / "module1_radar_and_d0.csv", index=False)
    df_m2.to_csv(OUT_DIR / "module2_d1_noon.csv", index=False)
    df_m3.to_csv(OUT_DIR / "module3_holding_noon.csv", index=False)
    df_m4_gates.to_csv(OUT_DIR / "module4_gates.csv", index=False)
    df_fric.to_csv(OUT_DIR / "module4_friction.csv", index=False)
    df_neigh.to_csv(OUT_DIR / "module4_neighborhood.csv", index=False)
    (OUT_DIR / "summary.json").write_text(json.dumps(p6.clean_json(summary), ensure_ascii=False, indent=2), encoding="utf-8")

    mr.write_midday_report(OUT_DIR, summary, df_radar, df_m1, df_m2, df_m3, df_m4_gates, df_fric, df_neigh)
    hyg = r0.verify_docs_hygiene(OUT_DIR)
    sta = p6.run_static_audit(OUT_DIR)
    summary["audits"]["doc_hygiene"] = hyg
    summary["audits"]["static_audit"] = sta
    (OUT_DIR / "summary.json").write_text(json.dumps(p6.clean_json(summary), ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"[Step3 DONE] {summary['meta']['elapsed_sec']}s | RSS={summary['meta']['peak_rss_mb']}/{trunc_aud['trunc_worker_rss_mb']} MB | "
        f"trunc={trunc_aud['passed']} (diff={trunc_aud['max_daily_ret_abs_diff']}) | kline={kl_aud['passed']} | "
        f"hygiene={hyg['passed']} | static={sta['passed']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
