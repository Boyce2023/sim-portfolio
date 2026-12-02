#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2a_is_slump_and_v32.py
Strictly IS-only (2021-11-16 .. 2024-12-31, NF_TRUNC + BD_TRUNC) evaluation of:
  1. Exogenous Slump + Non-Bear Regime Detectors (scale-invariant & raw, zero V23 NAV feedback).
  2. Path 2 (Zero-Miss V23.0 + Slump Empty-Slot): Original V3.2 (S1/S2/S3/S4/V32_MERGE, D0 & D0..D3 wave)
     under BOTH PREEMPT (0 missed V23) and HOLD_TO_EXIT at 120 bps CICC QMT friction.
  3. Path 1 Control (Pause V23.0 during slump, switch 100% to V3.2 Mode B) as falsification benchmark.
ZERO OOS (2025-2026) data is loaded or inspected!
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules
assert "akshare" not in sys.modules

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock2/v32_short_slump_regime_switch_20261202"
ADAPT_DIR = SIM / "backtests_astock2/v32_short_term_seamless_adapter_20261202"
COMP_PARQ = SIM / "backtests_astock/v22_cross_v3_fusion_20261201/data/daily_v22_v3_complement.parquet"
DMP_PARQ = Path("/Users/huaichuaibeimeng/claude-projects/output/china_policy_macro_rd027_20261125/rd029_daybyday_etf/cache/daily_market_panel_2000_20261125.parquet")
BD_TRUNC = Path("/tmp/v3_refine_bundle_trunc")

sys.path.insert(0, str(ADAPT_DIR))
sys.path.insert(0, str(SIM / "backtests_astock2/v32_overnight_grand_audit_20261202"))

import _adapter_sim_core as core  # noqa: E402
import _v32_sim_engine as vs  # noqa: E402


def build_exogenous_regime_features(cal: list[str], cutoff_str: str) -> pd.DataFrame:
    """
    Build strictly causal (T-1 close) exogenous market ecosystem features from DMP (2000..cutoff)
    plus complement raw daily fields (truncated <= cutoff_str). Zero future leakage!
    """
    dmp = pd.read_parquet(DMP_PARQ)
    dmp["d"] = pd.to_datetime(dmp["date"]).dt.strftime("%Y-%m-%d")
    dmp = dmp[dmp["d"] <= cutoff_str].sort_values("d").drop_duplicates("d").set_index("d")
    if "chinext_close" not in dmp.columns:
        dmp["chinext_close"] = (1.0 + dmp["chinext_cc_ret"].fillna(0.0)).cumprod() * 1000.0
    if "csi1000_close" not in dmp.columns:
        dmp["csi1000_close"] = (1.0 + dmp["csi1000_cc_ret"].fillna(0.0)).cumprod() * 1000.0

    c3 = dmp["csi300_close"].astype(float)
    cyb = dmp["chinext_close"].astype(float)
    c1k = dmp["csi1000_close"].astype(float)
    amt = dmp["total_amount_yi"].astype(float)
    zt = dmp["zt_cnt"].astype(float)
    dt = dmp["dt_cnt"].astype(float)
    strk = dmp["max_zt_streak"].astype(float)
    b3p = dmp["b3plus_cnt"].astype(float)
    brk = dmp["broken_rate"].astype(float)
    upr = dmp["up_ratio"].astype(float)

    dc = pd.read_parquet(COMP_PARQ, columns=["date", "n_b4p"])
    dc["d"] = dc["date"].astype(str).str[:10]
    dc = dc[dc["d"] <= cutoff_str].drop_duplicates("d").set_index("d")
    n_b4p = dc["n_b4p"].reindex(dmp.index).astype(float)

    bench_ret = dmp["bench_cc_ret"].astype(float) if "bench_cc_ret" in dmp.columns else c3.pct_change()
    vol20_calc = bench_ret.rolling(20, min_periods=10).std() * np.sqrt(242.0)
    amt_pct250_calc = amt.rolling(250, min_periods=60).rank(pct=True)

    cols: dict[str, pd.Series] = {}
    cols["c3_ab60_prev"] = (c3 >= c3.rolling(60).mean()).shift(1, fill_value=False).astype(bool)
    cols["cyb_ab60_prev"] = (cyb >= cyb.rolling(60).mean()).shift(1, fill_value=False).astype(bool)
    cols["c1k_ab60_prev"] = (c1k >= c1k.rolling(60).mean()).shift(1, fill_value=False).astype(bool)
    cols["any_ab60_prev"] = cols["c3_ab60_prev"] | cols["cyb_ab60_prev"] | cols["c1k_ab60_prev"]
    cols["g1b_prev"] = cols["c3_ab60_prev"] | cols["cyb_ab60_prev"]
    cols["c3_or_c1k_ab60_prev"] = cols["c3_ab60_prev"] | cols["c1k_ab60_prev"]

    cols["c3_r20_prev"] = (c3 / c3.shift(20) - 1.0).shift(1).fillna(0.0)
    cols["c3_r60_prev"] = (c3 / c3.shift(60) - 1.0).shift(1).fillna(0.0)
    cols["c1k_r20_prev"] = (c1k / c1k.shift(20) - 1.0).shift(1).fillna(0.0)

    cols["amt_5m_prev"] = amt.rolling(5).mean().shift(1)
    cols["amt_60m_prev"] = amt.rolling(60).mean().shift(1)
    cols["amt_5v60_prev"] = (amt.rolling(5).mean() / amt.rolling(60).mean()).shift(1)
    cols["amt_pct250_5m_prev"] = amt_pct250_calc.rolling(5).mean().shift(1)
    cols["vol20_prev"] = vol20_calc.shift(1)
    cols["vol20_5m_prev"] = vol20_calc.rolling(5).mean().shift(1)
    cols["vol20_pct250_prev"] = vol20_calc.rolling(250, min_periods=60).rank(pct=True).shift(1)

    cols["zt_5m_prev"] = zt.rolling(5).mean().shift(1)
    cols["zt_60m_prev"] = zt.rolling(60).mean().shift(1)
    cols["zt_5v60_prev"] = (zt.rolling(5).mean() / zt.rolling(60).mean().clip(lower=1.0)).shift(1)
    cols["dt_5m_prev"] = dt.rolling(5).mean().shift(1)
    cols["strk_5m_prev"] = strk.rolling(5).mean().shift(1)
    cols["strk_5max_prev"] = strk.rolling(5).max().shift(1)
    cols["b3p_5m_prev"] = b3p.rolling(5).mean().shift(1)
    cols["b4p_5m_prev"] = n_b4p.rolling(5, min_periods=1).mean().shift(1)
    cols["brk_5m_prev"] = brk.rolling(5).mean().shift(1)
    cols["upr_5m_prev"] = upr.rolling(5).mean().shift(1)

    df_f = pd.DataFrame(cols, index=dmp.index)
    return df_f.reindex(cal).reset_index()


def build_v32_picks_on_env(
    env: dict,
    ctx: dict,
    trades_by_fam: dict[str, pd.DataFrame],
    fams: tuple[str, ...],
    max_day_offset: int = 0,
    regime_mask: np.ndarray | None = None,
    gap_lo: float = -0.04,
    gap_hi: float = 0.04,
) -> dict[int, list[dict]]:
    """Build causal picks from V3.2 trades (D0 or D0..max_day_offset) optionally gated by regime_mask[t]."""
    v3_env = ctx["env"]
    picks: dict[int, list[dict]] = {}
    for fam in fams:
        tr_df = trades_by_fam[fam]
        for tr in tr_df.itertuples(index=False):
            c6 = str(tr.code).zfill(6)
            j_ad = env["c2j"].get(c6, -1)
            if j_ad < 0:
                continue
            ent_v3 = int(tr.ent_t)
            ex_v3 = int(tr.ex_t)
            for d in range(0, max_day_offset + 1):
                t_v3 = ent_v3 + d
                if t_v3 > ex_v3 or t_v3 >= v3_env.T:
                    break
                ds = str(v3_env.dates[t_v3])
                t_ad = env["d2i"].get(ds, -1)
                if t_ad < 0:
                    continue
                if regime_mask is not None and not regime_mask[t_ad]:
                    continue
                if not (env["ht"][t_ad, j_ad] and env["buy_d"][t_ad, j_ad] and env["ao"][t_ad, j_ad] > 0):
                    continue
                op_g = float(env["op_ret"][t_ad, j_ad]) if np.isfinite(env["op_ret"][t_ad, j_ad]) else 0.0
                if not (gap_lo <= op_g <= gap_hi):
                    continue
                picks.setdefault(t_ad, []).append({
                    "j": j_ad, "code": c6, "name": str(tr.name),
                    "strat": fam, "slice_tag": f"{fam}_D0_{max_day_offset}",
                    "day_offset": d, "score": float(tr.score),
                })
    return picks


def simulate_hold_to_exit_is(
    env: dict,
    picks_by_t: dict[int, list[dict]],
    v3_exit_dates_map: dict[tuple[str, str, str], str],
    entry_mode: str = "C_STRICT",
    rt_bps: int = 120,
    max_hold_days: int | None = None,
) -> dict:
    T = env["T"]
    cal = env["cal"]
    ht, sell_d, buy_d, ao, ac_ff = env["ht"], env["sell_d"], env["buy_d"], env["ao"], env["ac_ff"]
    elig_mask = env["c_strict_mask"] if entry_mode == "C_STRICT" else env["all_empty_mask"]
    st_by_buy = env["st_by_buy"]
    c_buy = rt_bps / 20000.0 - 0.00025
    c_sell = rt_bps / 20000.0 + 0.00025

    cash = 1.0
    st_pos = None
    st_eq = 0.0
    ad_pos = None
    last_ad_exit = -99
    dr = np.zeros(T, dtype=np.float64)
    ad_trades, st_missed, st_taken = [], [], 0

    for t in range(T):
        prev_eq = st_eq if st_pos is not None else (ad_pos["sh"] * ad_pos["last_ac"] if ad_pos is not None else cash)
        st_exited = False
        if st_pos is not None:
            st_eq *= st_pos["seg_map"].get(t, 1.0)
            if t == st_pos["ei"]:
                cash = st_eq; st_eq = 0.0; st_pos = None; st_exited = True; st_taken += 1
        tr_list = st_by_buy.get(t, []) if (st_pos is None and not st_exited) else []
        tr_today = tr_list[0] if tr_list else None

        if ad_pos is not None:
            held_d = t - ad_pos["ent_t"]
            want_ex = bool(ad_pos["pending_exit"]) or (cal[t] >= ad_pos["target_exit_date"]) or (max_hold_days is not None and held_d >= max_hold_days)
            if want_ex:
                j = ad_pos["j"]
                if ht[t, j] and sell_d[t, j] and np.isfinite(ao[t, j]) and ao[t, j] > 0:
                    ex_px = float(ao[t, j])
                    proc = ad_pos["sh"] * ex_px * (1.0 - c_sell)
                    ad_trades.append({
                        "strat": ad_pos["strat"], "code": ad_pos["code"], "entry_date": cal[ad_pos["ent_t"]],
                        "exit_date": cal[t], "ent_t": ad_pos["ent_t"], "ex_t": t, "hold_days": held_d,
                        "entry_px": ad_pos["px_in"], "exit_px": ex_px, "ret": float(proc / ad_pos["cb"] - 1.0),
                        "ret_pct": round((proc / ad_pos["cb"] - 1.0) * 100.0, 2), "exit_reason": "HOLD_EXIT",
                    })
                    cash = proc; ad_pos = None; last_ad_exit = t

        if tr_today is not None:
            if ad_pos is None:
                m_val = tr_today["seg_map"].get(t, 1.0)
                st_eq = cash * m_val; cash = 0.0
                if t == tr_today["ei"]:
                    cash = st_eq; st_eq = 0.0; st_taken += 1
                else:
                    st_pos = tr_today
            else:
                st_missed.append(tr_today)

        if ad_pos is None and st_pos is None and tr_today is None and (t - last_ad_exit >= 1) and elig_mask[t] and t < T - 1:
            for c in picks_by_t.get(t, []):
                jc = int(c["j"])
                if ht[t, jc] and buy_d[t, jc] and np.isfinite(ao[t, jc]) and ao[t, jc] > 0:
                    px_in = float(ao[t, jc])
                    sh = (cash / (1.0 + c_buy)) / px_in
                    t_ex_d = v3_exit_dates_map.get((c["strat"], c["code"], cal[t]), cal[-1])
                    ad_pos = {"j": jc, "code": c["code"], "strat": c["strat"], "ent_t": t, "px_in": px_in, "cb": cash,
                              "sh": sh, "last_ac": px_in, "pending_exit": False, "target_exit_date": t_ex_d}
                    cash = 0.0
                    break

        if st_pos is not None:
            end_eq = st_eq
        elif ad_pos is not None:
            j = ad_pos["j"]
            cur_ac = float(ac_ff[t, j]) if (ht[t, j] and np.isfinite(ac_ff[t, j]) and ac_ff[t, j] > 0) else ad_pos["last_ac"]
            ad_pos["last_ac"] = cur_ac
            end_eq = ad_pos["sh"] * cur_ac
        else:
            end_eq = cash
        dr[t] = end_eq / max(prev_eq, 1e-12) - 1.0

    return {"daily_ret": dr, "ad_trades": pd.DataFrame(ad_trades), "n_missed_short": len(st_missed), "st_taken": st_taken}


def main() -> None:
    t0 = time.time()
    print("[Step2a] Loading IS-truncated V23 & V3.2 (cutoff 2024-12-31)...", flush=True)
    env_is = core.load_adapter_env("V23", cutoff_str="2024-12-31")
    cal_is = env_is["cal"]
    T_is = env_is["T"]
    exo = build_exogenous_regime_features(cal_is, cutoff_str="2024-12-31")

    ctx_is = vs.load_v32_context(core.NF_TRUNC, BD_TRUNC, cutoff_str="2024-12-31")
    trades_by_fam: dict[str, pd.DataFrame] = {}
    v3_exit_map: dict[tuple[str, str, str], str] = {}
    v3_modeB_streams: dict[str, np.ndarray] = {}
    v3_d2i = {str(d): i for i, d in enumerate(ctx_is["env"].dates)}
    idx_align = np.array([v3_d2i[d] for d in cal_is], dtype=np.int32)

    for nm, spec in [("S1", {"S1": vs.V32_SPEC["S1"]}),
                     ("S2", {"S2": vs.V32_SPEC["S2"]}),
                     ("S3", {"S3": vs.V32_SPEC["S3"]}),
                     ("S4", {"S4": vs.V32_SPEC["S4"]}),
                     ("V32_MERGE", vs.V32_SPEC),
                     ("S234", {k: vs.V32_SPEC[k] for k in ("S2", "S3", "S4")})]:
        r_v3, _ = vs.sim_v32(ctx_is, strat_spec=spec, mode="PURE_TIME_NO_SL", arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", swap_fams=(), s5a_mode="skip")
        trades_by_fam[nm] = r_v3["trades"]
        s = r_v3["daily_ret"][idx_align].copy()
        s[0] = 0.0
        v3_modeB_streams[nm] = s
        for tr in r_v3["trades"].itertuples(index=False):
            v3_exit_map[(str(tr.orig_strat), str(tr.code).zfill(6), str(tr.entry_date))] = str(tr.exit_date)

    non_bear_any = exo["any_ab60_prev"].to_numpy(bool)
    non_bear_g1b = exo["g1b_prev"].to_numpy(bool)
    non_bear_c3 = exo["c3_ab60_prev"].to_numpy(bool)
    non_crash = (exo["c3_r20_prev"].to_numpy(float) > -0.04) & (exo["c3_r60_prev"].to_numpy(float) > -0.08)

    amt_c1 = (exo["amt_pct250_5m_prev"].to_numpy(float) <= 0.40) | (exo["amt_5v60_prev"].to_numpy(float) <= 0.88)
    amt_c2 = (exo["amt_pct250_5m_prev"].to_numpy(float) <= 0.35)
    amt_raw = (exo["amt_5m_prev"].to_numpy(float) <= 9500.0)
    vol_c1 = (exo["vol20_prev"].to_numpy(float) <= 0.15)
    vol_c2 = (exo["vol20_prev"].to_numpy(float) <= 0.14)
    zt_c1 = (exo["zt_5m_prev"].to_numpy(float) <= 50.0) | (exo["zt_5v60_prev"].to_numpy(float) <= 0.85)
    b4_c1 = (exo["b4p_5m_prev"].to_numpy(float) <= 2.0) | (exo["strk_5m_prev"].to_numpy(float) <= 5.0)
    dt_ok = (exo["dt_5m_prev"].to_numpy(float) <= 15.0)
    exo_score = amt_c1.astype(int) + vol_c1.astype(int) + zt_c1.astype(int) + b4_c1.astype(int)

    regimes = {
        "ALL_DAYS": np.ones(T_is, dtype=bool),
        "R1_NONBEAR_ANY": non_bear_any,
        "R2_VOL15_NONBEAR": vol_c1 & dt_ok & non_bear_any,
        "R3_AMT_PCT40_VOL15_NB": amt_c1 & vol_c1 & dt_ok & non_bear_any,
        "R4_AMT_PCT35_VOL14_NB": amt_c2 & vol_c2 & dt_ok & non_bear_any,
        "R5_ECO3of4_NB": (exo_score >= 3) & dt_ok & non_bear_any,
        "R6_ECO2of4_NB": (exo_score >= 2) & dt_ok & non_bear_any,
        "R7_AMT9500_B4P2_NB": amt_raw & b4_c1 & dt_ok & non_bear_any,
        "R8_ZT50_VOL15_NB": zt_c1 & vol_c1 & dt_ok & non_bear_any,
        "R9_NOCASHCRASH_ECO3": (exo_score >= 3) & dt_ok & non_crash,
        "R10_NONBEAR_C3": non_bear_c3,
    }

    print("\n=== [Step2a IS] Exogenous Slump Regimes Summary (IS T=760) ===", flush=True)
    base_nav_is = float(np.prod(1.0 + env_is["dr_base"]))
    for rnm, rm in regimes.items():
        n_d = int(rm.sum())
        n_c = int((rm & env_is["c_strict_mask"]).sum())
        v23_m = float(np.prod(1.0 + env_is["dr_base"][rm]))
        v32_m = float(np.prod(1.0 + v3_modeB_streams["V32_MERGE"][rm]))
        v32_cm = float(np.prod(1.0 + v3_modeB_streams["V32_MERGE"][rm & env_is["c_strict_mask"]])) if n_c else 1.0
        print(f"  {rnm:24s} | days={n_d:3d} (C_STRICT={n_c:3d}) | V23={v23_m:9.2f}x | V32B={v32_m:5.3f}x | V32B_in_empty={v32_cm:5.3f}x")

    print("\n=== [Step2a IS] Path 2 (Zero-Miss V23 + Original V3.2 in Exogenous Regimes, 120 bps) ===", flush=True)
    p2_rows = []
    for rnm, rm in regimes.items():
        for eng_lbl, fams, max_d in [
            ("S1_D0", ("S1",), 0), ("S2_D0", ("S2",), 0), ("S3_D0", ("S3",), 0), ("S4_D0", ("S4",), 0),
            ("V32_D0", ("V32_MERGE",), 0), ("V32_D0_D3", ("V32_MERGE",), 3),
            ("S2_D0_D3", ("S2",), 3), ("S3_D0_D3", ("S3",), 3), ("S234_D0", ("S234",), 0),
        ]:
            pk = build_v32_picks_on_env(env_is, ctx_is, trades_by_fam, fams, max_day_offset=max_d, regime_mask=rm)
            sr = core.simulate_short_slot_overlay(env_is, pk, entry_mode="C_STRICT", preempt_policy="EXACT_TRIGGER", rt_bps=120)
            ev = core.eval_adapter_metrics(env_is, sr, f"{rnm}|{eng_lbl}")
            wis = ev["windows"]["IS_21_24"]
            p2_rows.append({
                "regime": rnm, "engine": eng_lbl, "mode": "PREEMPT_0930",
                "n_ad": wis["n_ad"], "wr": wis["ad_wr_pct"], "mean_pct": wis["ad_mean_pct"],
                "hold": wis["ad_avg_hold"], "missed_v23": ev["n_missed_short"],
                "ratio_is": wis["ratio_vs_base"], "ex3_is": wis["ratio_ex_top3"],
                "mdd_is": wis["mdd_pct"], "dmdd": wis["delta_mdd_pp"],
            })
            if eng_lbl in ("V32_D0", "S3_D0", "S2_D0") and rnm in ("ALL_DAYS", "R3_AMT_PCT40_VOL15_NB", "R5_ECO3of4_NB", "R6_ECO2of4_NB"):
                sr_h = simulate_hold_to_exit_is(env_is, pk, v3_exit_map, entry_mode="C_STRICT", rt_bps=120)
                nav_h = float(np.prod(1.0 + sr_h["daily_ret"]))
                t_h = sr_h["ad_trades"]
                p2_rows.append({
                    "regime": rnm, "engine": eng_lbl, "mode": "HOLD_TO_EXIT",
                    "n_ad": len(t_h), "wr": round(float((t_h["ret"] > 0).mean() * 100), 1) if len(t_h) else 0.0,
                    "mean_pct": round(float(t_h["ret_pct"].mean()), 2) if len(t_h) else 0.0,
                    "hold": round(float(t_h["hold_days"].mean()), 2) if len(t_h) else 0.0,
                    "missed_v23": sr_h["n_missed_short"],
                    "ratio_is": round(nav_h / base_nav_is, 4), "ex3_is": np.nan,
                    "mdd_is": np.nan, "dmdd": np.nan,
                })

    p2_df = pd.DataFrame(p2_rows)
    p2_df.to_csv(OUT_DIR / "step2a_is_v32_in_slump.csv", index=False)
    print(p2_df[p2_df["n_ad"] > 0].sort_values("ratio_is", ascending=False).head(35).to_string(index=False))

    print("\n=== [Step2a IS] Path 1 Control (Pause V23.0 + Run V3.2 Mode B, 120 bps cross-switch) ===", flush=True)
    nav23 = np.cumprod(1.0 + env_is["dr_base"])
    r20_lag1 = np.full(T_is, np.nan)
    r20_lag1[21:] = nav23[20:-1] / nav23[:-21] - 1.0
    p1_masks = {
        "P1_V23_ROLL20_LAG1_LE0": np.nan_to_num(r20_lag1 <= 0.0, nan=False),
        "P1_V23_ROLL20_LAG1_LE0_NB": np.nan_to_num(r20_lag1 <= 0.0, nan=False) & non_bear_any,
        "P1_R3_AMT40_VOL15_NB": regimes["R3_AMT_PCT40_VOL15_NB"],
        "P1_R5_ECO3of4_NB": regimes["R5_ECO3of4_NB"],
        "P1_R6_ECO2of4_NB": regimes["R6_ECO2of4_NB"],
    }
    for pnm, pm in p1_masks.items():
        dr_p1 = np.zeros(T_is, dtype=np.float64)
        in_long = False
        n_sw = 0
        n_missed_v23 = 0
        for t in range(T_is):
            if pm[t]:
                if not in_long:
                    in_long = True; n_sw += 1
                    dr_p1[t] = (1.0 + v3_modeB_streams["V32_MERGE"][t]) * (1.0 - 0.006) - 1.0
                else:
                    dr_p1[t] = v3_modeB_streams["V32_MERGE"][t]
                if t in env_is["st_by_buy"]:
                    n_missed_v23 += 1
            else:
                if in_long:
                    in_long = False; n_sw += 1
                    dr_p1[t] = (1.0 + env_is["dr_base"][t]) * (1.0 - 0.006) - 1.0
                else:
                    dr_p1[t] = env_is["dr_base"][t]
        nav_p1 = float(np.prod(1.0 + dr_p1))
        print(f"  {pnm:28s}: days={int(pm.sum()):3d} | switches={n_sw:2d} | missed_v23={n_missed_v23:2d} | ratio_vs_V23_IS={nav_p1 / base_nav_is:.6f}x")

    print(f"\n[Step2a] Done in {time.time()-t0:.1f}s | RSS={core.peak_rss_mb()} MB")


if __name__ == "__main__":
    main()
