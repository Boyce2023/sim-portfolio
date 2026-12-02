#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2e_is_finalize_candidates.py
Strictly IS-only (<= 2024-12-31, NF_TRUNC + BD_TRUNC):
  1. Properly test Engine 2 (`SLUMP_SB`) at selective thresholds (96..106) + ignition variant (`SLUMP_SB_IGN`).
  2. Check persistence / hysteresis on exogenous slump (`1d` vs `2d` entry, `D0..D3` / `D0..D5` / `D0..D8` / `D0..FULL`).
  3. Check execution timing & yield modes strictly on IS (PREEMPT_0930 vs STRICT_CAUSAL_0930 vs ALL_EMPTY_T1 vs HOLD_TO_EXIT).
  4. Print exact IS trades of top Engine 1 / Engine 2 / Stacked candidates and LOCK final list before OOS!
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
BD_TRUNC = Path("/tmp/v3_refine_bundle_trunc")

sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(ADAPT_DIR))
sys.path.insert(0, str(SIM / "backtests_astock2/v32_overnight_grand_audit_20261202"))

import _adapter_sim_core as core  # noqa: E402
import _v32_sim_engine as vs  # noqa: E402
from step2a_is_slump_and_v32 import build_exogenous_regime_features  # noqa: E402
from step2b_is_slump_slowbull_card import build_causal_v32_wave_picks  # noqa: E402
from step2c_is_calibrate_and_compare import compute_exogenous_masks, merge_picks_priority  # noqa: E402
from step2d_is_engine2_and_stacking import build_high_precision_slowbull_picks  # noqa: E402


def build_slowbull_ignition_picks(
    env: dict,
    regime_mask: np.ndarray,
    thr: int = 80,
    min_r1: float = 0.02,
    min_amtr: float = 1.20,
    gap_lo: float = -0.03,
    gap_hi: float = 0.03,
) -> dict[int, list[dict]]:
    """Slump Slow-Bull with ignition confirmation (r1 >= 2%, amt_ratio20 >= 1.2, close > open & prev_high)."""
    T = env["T"]
    cal = env["cal"]
    nf_dir = env["nf_dir"]
    target_days = [t for t in range(2, T - 1) if regime_mask[t]]
    if not target_days:
        return {}

    t_arr = np.array(target_days, dtype=np.int32)
    nf_dates = np.load(nf_dir / "dates.npy").astype("<U10")
    nf_d2i = {str(d): i for i, d in enumerate(nf_dates)}
    nf_ts = np.array([nf_d2i[cal[t - 1]] for t in t_arr], dtype=np.int32)
    nf_ts_m1 = np.array([nf_d2i[cal[t - 2]] for t in t_arr], dtype=np.int32)

    _ts = lambda nm, dt=np.float32: np.asarray(np.load(nf_dir / f"{nm}.npy", mmap_mode="r")[nf_ts], dtype=dt)
    ht_ts = _ts("has_trade", bool)
    trad_ts = _ts("tradable_T", bool)
    isst_ts = _ts("is_st", bool)
    gov_ts = _ts("gov_block", bool)
    dl_ts = _ts("days_listed")
    cr_ts = _ts("close_raw")
    a20_ts = _ts("amt20_yi")
    ac_ts = _ts("adj_close")
    ao_ts = _ts("adj_open")
    m20_ts = _ts("ma20")
    m60_ts = _ts("ma60")
    m20s = _ts("ma20_slope5")
    r1 = _ts("r1")
    r20 = _ts("r20")
    amtr = _ts("amt_ratio20")
    xq5 = _ts("xq_surge_5v60")
    zt_ts = _ts("zt_flag", bool)
    prev_ah = np.asarray(np.load(nf_dir / "adj_high.npy", mmap_mode="r")[nf_ts_m1], dtype=np.float32)

    f_sw1_zt5 = _ts("f_sw1_zt_pct_5d")
    f_sw2_ash = _ts("f_sw2_amt_share_z60")
    f_sw2_d20 = _ts("f_sw2_desoe_20d")
    f_fh_qoq = _ts("f_fh_sweet_qoq")
    f_br_acc = _ts("f_br_cov_accel")
    f_us_bk = _ts("f_us_bkt_r20")
    pm_hold = _ts("pm_hold")
    op_t = env["op_ret"][t_arr]

    gate = (
        env["non_bj"][None, :] & ht_ts & trad_ts & (~isst_ts) & (~gov_ts)
        & (dl_ts >= 120) & (cr_ts >= 1.5) & (a20_ts >= 3.0)
        & np.isfinite(m20_ts) & np.isfinite(m60_ts) & (m20_ts > m60_ts)
        & np.isfinite(ac_ts) & (ac_ts >= m20_ts) & (ac_ts > ao_ts)
        & np.isfinite(prev_ah) & (ac_ts > prev_ah)
        & np.isfinite(m20s) & (m20s > 0.004)
        & (r1 >= min_r1) & (amtr >= min_amtr)
        & (~zt_ts) & (np.nan_to_num(xq5, nan=0.0) < 2.5)
        & np.isfinite(r20) & (r20 >= 0.0) & (r20 <= 0.30)
        & env["ht"][t_arr] & env["buy_d"][t_arr] & (~env["is_st"][t_arr])
        & np.isfinite(env["ao"][t_arr]) & (env["ao"][t_arr] > 0)
        & np.isfinite(op_t) & (op_t >= gap_lo) & (op_t <= gap_hi)
    )

    c_slp = np.where(m20s >= 0.020, 12, np.where(m20s >= 0.010, 7, 3))
    c_ign = np.where(r1 >= 0.05, 10, np.where(r1 >= 0.03, 6, 3)) + np.where(amtr >= 1.5, 6, 3)
    c_sec = np.where(f_sw1_zt5 <= 0.010, 6, np.where(f_sw1_zt5 <= 0.020, 3, 0)) + np.where(f_sw2_ash <= 0.0, 6, 0) + np.where(f_sw2_d20 >= 0.65, 6, 0)
    c_inst = np.where(f_fh_qoq >= 0.75, 6, np.where(pm_hold >= 3.0, 4, 0)) + np.where(f_br_acc >= 1.4, 5, 0)
    c_us = np.where(f_us_bk >= 0.05, 6, np.where(f_us_bk >= 0.02, 3, 0))
    sc_mat = 50 + c_slp + c_ign + c_sec + c_inst + c_us

    picks: dict[int, list[dict]] = {}
    for k, t in enumerate(target_days):
        mk = gate[k] & (sc_mat[k] >= thr)
        if not mk.any():
            continue
        js = np.flatnonzero(mk)
        ord_i = np.lexsort((-a20_ts[k, js], -m20s[k, js], -sc_mat[k, js]))[:3]
        picks[t] = [{
            "j": int(js[i]), "code": str(env["codes"][js[i]]), "name": str(env["codes"][js[i]]),
            "strat": "SLUMP_SB_IGN", "slice_tag": f"SLUMP_SB_IGN_T{thr}", "day_offset": 0, "score": float(sc_mat[k, js[i]]),
        } for i in ord_i]
    return picks


def sim_hold_to_exit_exact(env: dict, picks_by_t: dict[int, list[dict]], rt_bps: int = 120, max_hold_days: int | None = None) -> dict:
    """Exact HOLD_TO_EXIT using v3_exit_date attached to each pick (or max_hold_days)."""
    T, cal = env["T"], env["cal"]
    ht, sell_d, buy_d, ao, ac_ff = env["ht"], env["sell_d"], env["buy_d"], env["ao"], env["ac_ff"]
    elig_mask = env["c_strict_mask"]
    st_by_buy = env["st_by_buy"]
    c_buy = rt_bps / 20000.0 - 0.00025
    c_sell = rt_bps / 20000.0 + 0.00025
    cash, st_pos, st_eq, ad_pos, last_ad_exit = 1.0, None, 0.0, None, -99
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
            want_ex = bool(ad_pos["pending_exit"]) or (ad_pos["target_exit"] is not None and cal[t] >= ad_pos["target_exit"]) or (max_hold_days is not None and held_d >= max_hold_days)
            if want_ex:
                j = ad_pos["j"]
                if ht[t, j] and sell_d[t, j] and np.isfinite(ao[t, j]) and ao[t, j] > 0:
                    ex_px = float(ao[t, j])
                    proc = ad_pos["sh"] * ex_px * (1.0 - c_sell)
                    ad_trades.append({
                        "strat": ad_pos["strat"], "code": ad_pos["code"], "entry_date": cal[ad_pos["ent_t"]],
                        "exit_date": cal[t], "hold_days": held_d, "ret": float(proc / ad_pos["cb"] - 1.0),
                        "ret_pct": round((proc / ad_pos["cb"] - 1.0) * 100.0, 2),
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
                    ad_pos = {"j": jc, "code": c["code"], "strat": c["strat"], "ent_t": t, "px_in": px_in, "cb": cash,
                              "sh": sh, "last_ac": px_in, "pending_exit": False, "target_exit": c.get("v3_exit_date")}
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
    env_is = core.load_adapter_env("V23", cutoff_str="2024-12-31")
    cal_is = env_is["cal"]
    base_nav_is = float(np.prod(1.0 + env_is["dr_base"]))
    exo = build_exogenous_regime_features(cal_is, cutoff_str="2024-12-31")
    masks = compute_exogenous_masks(exo)
    # Also add 2-day persistent EXO3_NB_ANY
    m_e3 = masks["EXO3_NB_ANY"]
    m_e3_2d = np.r_[False, m_e3[1:] & m_e3[:-1]]
    masks["EXO3_NB_ANY_2D"] = m_e3_2d

    ctx_is = vs.load_v32_context(core.NF_TRUNC, BD_TRUNC, cutoff_str="2024-12-31")
    r_merge, _ = vs.sim_v32(ctx_is, strat_spec=vs.V32_SPEC, mode="PURE_TIME_NO_SL",
                            arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", swap_fams=(), s5a_mode="skip")
    tr_merge = r_merge["trades"]
    r_s3a, _ = vs.sim_v32(ctx_is, strat_spec={"S3": vs.V32_SPEC["S3"]}, mode="PURE_TIME_NO_SL",
                          arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", swap_fams=(), s5a_mode="skip")
    pk_c1 = build_causal_v32_wave_picks(env_is, ctx_is, r_s3a["trades"], max_day_offset=0, regime_mask=None, allowed_strats=("S3",))

    def _eval(name: str, pk: dict, em: str = "C_STRICT", pp: str = "EXACT_TRIGGER") -> dict:
        sr = core.simulate_short_slot_overlay(env_is, pk, entry_mode=em, preempt_policy=pp, rt_bps=120)
        ev = core.eval_adapter_metrics(env_is, sr, name)
        wis = ev["windows"]["IS_21_24"]
        return {
            "name": name, "em": em, "pp": pp, "n_ad": wis["n_ad"], "wr": wis["ad_wr_pct"],
            "mean": wis["ad_mean_pct"], "hold": wis["ad_avg_hold"],
            "missed": ev["n_missed_short"], "ld": ev["n_limitdown_locks"],
            "IS_ratio": wis["ratio_vs_base"], "IS_ex3": wis["ratio_ex_top3"],
            "y22": ev["windows"]["Y2022"]["ratio_vs_base"], "y23": ev["windows"]["Y2023"]["ratio_vs_base"], "y24": ev["windows"]["Y2024"]["ratio_vs_base"],
            "mdd": wis["mdd_pct"], "dmdd": wis["delta_mdd_pp"],
        }

    print("=== [Step2e IS] 1. Selective SLUMP_SB (96..106) & SLUMP_SB_IGN in EXO3_NB_ANY / EXO2_NB_ANY ===")
    sb_rows = []
    for rnm in ("EXO3_NB_ANY", "EXO2_NB_ANY"):
        for thr in (96, 98, 100, 102, 104, 106):
            pk_sb, _ = build_high_precision_slowbull_picks(env_is, masks[rnm], thr=thr)
            sb_rows.append(_eval(f"SB_T{thr}_{rnm}", pk_sb))
        for thr in (75, 80, 85, 90, 95):
            pk_ig = build_slowbull_ignition_picks(env_is, masks[rnm], thr=thr)
            sb_rows.append(_eval(f"SB_IGN_T{thr}_{rnm}", pk_ig))
            if thr in (80, 85):
                sb_rows.append(_eval(f"STACK_C1_SB_IGN_T{thr}_{rnm}", merge_picks_priority(pk_c1, pk_ig)))
    print(pd.DataFrame(sb_rows).sort_values("IS_ratio", ascending=False).head(15).to_string(index=False))

    print("\n=== [Step2e IS] 2. Engine 1 (V32_MERGE) Wave Offset & Persistence Plateau + Execution Timing ===")
    e1_rows = [_eval("BASE_C1_S3_D0", pk_c1)]
    for rnm in ("EXO3_NB_ANY", "EXO3_NB_ANY_2D", "EXO3_NB_G1B", "EXO2_NB_ANY"):
        for dmax in (2, 3, 4, 5, 7, 10):
            pk_m = build_causal_v32_wave_picks(env_is, ctx_is, tr_merge, max_day_offset=dmax, regime_mask=masks[rnm])
            e1_rows.append(_eval(f"E1_{rnm}_D0_{dmax}", pk_m))
            e1_rows.append(_eval(f"STACK_C1_{rnm}_D0_{dmax}", merge_picks_priority(pk_c1, pk_m)))
    e1_df = pd.DataFrame(e1_rows)
    print(e1_df.sort_values("IS_ratio", ascending=False).head(25).to_string(index=False))

    print("\n=== [Step2e IS] 3. Execution Timing Stress (C_STRICT vs STRICT_CAUSAL_0930 vs ALL_EMPTY_T1 vs HOLD_TO_EXIT) ===")
    for nm, pk in [
        ("E1_EXO3_NB_ANY_D0_5", build_causal_v32_wave_picks(env_is, ctx_is, tr_merge, max_day_offset=5, regime_mask=masks["EXO3_NB_ANY"])),
        ("STACK_C1_EXO3_NB_ANY_D0_5", merge_picks_priority(pk_c1, build_causal_v32_wave_picks(env_is, ctx_is, tr_merge, max_day_offset=5, regime_mask=masks["EXO3_NB_ANY"]))),
        ("STACK_C1_EXO3_NB_ANY_D0_3", merge_picks_priority(pk_c1, build_causal_v32_wave_picks(env_is, ctx_is, tr_merge, max_day_offset=3, regime_mask=masks["EXO3_NB_ANY"]))),
    ]:
        for em, pp in [("C_STRICT", "EXACT_TRIGGER"), ("C_STRICT", "STRICT_CAUSAL_0930"), ("ALL_EMPTY_T1", "EXACT_TRIGGER")]:
            r = _eval(nm, pk, em=em, pp=pp)
            print(f"  {nm:26s} | {em:12s} | {pp:18s} | n={r['n_ad']:2d} wr={r['wr']:5.1f}% mean={r['mean']:+5.2f}% missed={r['missed']:2d} IS={r['IS_ratio']:.4f}x ex3={r['IS_ex3']:.4f}x")
        sr_h = sim_hold_to_exit_exact(env_is, pk, rt_bps=120)
        nav_h = float(np.prod(1.0 + sr_h["daily_ret"]))
        t_h = sr_h["ad_trades"]
        print(f"  {nm:26s} | C_STRICT     | HOLD_TO_EXIT       | n={len(t_h):2d} wr={(t_h['ret']>0).mean()*100 if len(t_h) else 0:5.1f}% mean={t_h['ret_pct'].mean() if len(t_h) else 0:+5.2f}% missed={sr_h['n_missed_short']:2d} IS={nav_h/base_nav_is:.4f}x")

    # Print exact IS trades for STACK_C1_EXO3_NB_ANY_D0_5
    pk_top = merge_picks_priority(pk_c1, build_causal_v32_wave_picks(env_is, ctx_is, tr_merge, max_day_offset=5, regime_mask=masks["EXO3_NB_ANY"]))
    sr_top = core.simulate_short_slot_overlay(env_is, pk_top, entry_mode="C_STRICT", preempt_policy="EXACT_TRIGGER", rt_bps=120)
    print("\n=== [Step2e IS] Exact IS Trades of STACK_C1_EXO3_NB_ANY_D0_5 (120 bps) ===")
    print(sr_top["ad_trades"][["entry_date", "exit_date", "hold_days", "strat", "slice_tag", "code", "name", "score", "ret_pct", "exit_reason"]].to_string(index=False))

    del ctx_is
    gc.collect()
    print(f"\n[Step2e] Done in {time.time()-t0:.1f}s | RSS={core.peak_rss_mb()} MB")


if __name__ == "__main__":
    main()
