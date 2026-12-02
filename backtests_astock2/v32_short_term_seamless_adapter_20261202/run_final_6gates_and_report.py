#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_final_6gates_and_report.py
Memory-lean (< 1500 MB RSS) complete verification & 6-gate audit for V3.2 Seamless Short-Slot Adapter
on V23.0 (282 trades) and V22.0 (277 trades) with 30/60/90/120/150 bps QMT friction.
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

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock2/v32_short_term_seamless_adapter_20261202"
BD_FULL = Path("/tmp/v3_refine_bundle_full")
BD_TRUNC = Path("/tmp/v3_refine_bundle_trunc")

sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(SIM / "backtests_astock2/v32_overnight_grand_audit_20261202"))
sys.path.insert(0, str(SIM / "backtests_astock2/v32_midday_extension_audit_20261202"))

import _adapter_sim_core as core  # noqa: E402
import _midday_helpers as mh  # noqa: E402
import _step_b_scorecards as sb  # noqa: E402
import _v32_sim_engine as vs  # noqa: E402
import step_b8_oos_and_6gates as s8  # noqa: E402


def _extract_s3_trades(nf_dir: Path, bundle_dir: Path, cutoff_str: str | None = None) -> dict[tuple[int, int], pd.DataFrame]:
    """Load V3.2 context once, simulate S3 (thr x wave_H grid) cleanly, then free ctx."""
    ctx = vs.load_v32_context(nf_dir, bundle_dir, cutoff_str=cutoff_str)
    out = {}
    # Base S3 (118, 10) + neighborhood grid
    pairs = [(118, 10), (116, 10), (117, 10), (119, 10), (120, 10), (118, 5), (118, 8), (118, 12), (118, 15)]
    for th, hh in pairs:
        r, _ = vs.sim_v32(ctx, strat_spec={"S3": ("S3", th, hh)}, mode="PURE_TIME_NO_SL",
                          arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", swap_fams=(), s5a_mode="skip")
        out[(th, hh)] = r["trades"].copy()
    del ctx
    gc.collect()
    return out


def _s3_df_to_picks(env: dict, tr_df: pd.DataFrame, gap_lo: float = -0.04, gap_hi: float = 0.04, only_20cm: bool = False) -> dict[int, list[dict]]:
    picks: dict[int, list[dict]] = {}
    for tr in tr_df.itertuples(index=False):
        c6 = str(tr.code).zfill(6)
        if only_20cm and not c6.startswith(("300", "301", "688", "689")):
            continue
        t_ad = env["d2i"].get(str(tr.entry_date), -1)
        j_ad = env["c2j"].get(c6, -1)
        if t_ad >= 0 and j_ad >= 0 and env["ht"][t_ad, j_ad] and env["buy_d"][t_ad, j_ad] and env["ao"][t_ad, j_ad] > 0:
            op_g = float(env["op_ret"][t_ad, j_ad]) if np.isfinite(env["op_ret"][t_ad, j_ad]) else 0.0
            if gap_lo <= op_g <= gap_hi:
                picks.setdefault(t_ad, []).append({
                    "j": j_ad, "code": c6, "name": str(tr.name),
                    "strat": "S3_D0", "slice_tag": "S3_D0", "score": float(tr.score),
                })
    return picks


def _trunc_worker() -> None:
    s3_map = _extract_s3_trades(core.NF_TRUNC, BD_TRUNC, cutoff_str="2024-12-31")
    env_tr = core.load_adapter_env("V23", cutoff_str="2024-12-31")
    pk_c1 = _s3_df_to_picks(env_tr, s3_map[(118, 10)], gap_lo=-0.04, gap_hi=0.04)
    pk_c5, _ = sb.build_locked_picks(env_tr, pk_c1, variant="BAL", thr=100, streak_min=2, gap_lo=-0.03, gap_hi=0.015, use_s3_d0=True)
    res = {}
    for nm, pk in [("C1_S3_D0_ALONE", pk_c1), ("C5_TIER_BAL_T100_S3D0", pk_c5)]:
        sr = core.simulate_short_slot_overlay(env_tr, pk, entry_mode="C_STRICT", rt_bps=120)
        tr = sr["ad_trades"]
        closed = [
            [str(r.entry_date), str(r.exit_date), str(r.code), round(float(r.ret), 6)]
            for r in tr[(tr["exit_date"] <= "2024-12-31") & (tr["exit_reason"] != "HOLDING_OPEN_EOD")].itertuples(index=False)
        ] if not tr.empty else []
        res[nm] = {"daily_ret": [float(x) for x in sr["daily_ret"]], "closed": closed}
    print(json.dumps({"T": env_tr["T"], "rss_mb": core.peak_rss_mb(), "configs": res}))


def main() -> None:
    t0 = time.time()
    s3_map = _extract_s3_trades(core.NF_FULL, BD_FULL)
    env_v23 = core.load_adapter_env("V23")

    # 1. C1_S3_D0_ALONE full stress & mode matrix on V23.0
    pk_c1 = _s3_df_to_picks(env_v23, s3_map[(118, 10)], gap_lo=-0.04, gap_hi=0.04)
    c1_matrix = []
    for em in ("C_STRICT", "C_WIDE", "ALL_EMPTY_T1"):
        for pp, sw_b in [("EXACT_TRIGGER", 0), ("STRICT_CAUSAL_0930", 0)]:
            if em != "C_STRICT" and pp != "EXACT_TRIGGER":
                continue
            for bps in (30, 60, 90, 120, 150):
                if (em != "C_STRICT" or pp != "EXACT_TRIGGER") and bps not in (30, 120):
                    continue
                sr = core.simulate_short_slot_overlay(env_v23, pk_c1, entry_mode=em, preempt_policy=pp, rt_bps=bps, switch_extra_bps=sw_b)
                ev = core.eval_adapter_metrics(env_v23, sr, f"C1|{em}|{pp}|{bps}")
                w5, wis, woos = ev["windows"]["FULL_5Y"], ev["windows"]["IS_21_24"], ev["windows"]["OOS_25_26"]
                c1_matrix.append({
                    "short_ver": "V23", "entry_mode": em, "preempt": pp, "rt_bps": bps,
                    "n_ad": w5["n_ad"], "fill_pct": ev["empty_filled_pct"], "hold": w5["ad_avg_hold"],
                    "wr": w5["ad_wr_pct"], "mean": w5["ad_mean_pct"], "med": w5["ad_med_pct"],
                    "missed": ev["n_missed_short"], "ld_locks": ev["n_limitdown_locks"],
                    "r_is": wis["ratio_vs_base"], "r_oos": woos["ratio_vs_base"], "r_v22oos": ev["windows"]["V22_OOS_24H2_26"]["ratio_vs_base"],
                    "r_5y": w5["ratio_vs_base"], "ex3_5y": w5["ratio_ex_top3"], "ad_ex3": w5["ad_ex3_mult"],
                    "mdd": w5["mdd_pct"], "dmdd": w5["delta_mdd_pp"],
                    "calmar": w5["calmar"], "base_calmar": round(float(core.eval_adapter_metrics(env_v23, core.simulate_short_slot_overlay(env_v23, {}))["windows"]["FULL_5Y"]["calmar"]), 2),
                })

    # 2. G4 Neighborhood Plateau for C1_S3_D0_ALONE (thr x wave_H x gap_hi x gap_lo x cap)
    nb_rows = []
    for (th, hh), tr_df in sorted(s3_map.items()):
        pk = _s3_df_to_picks(env_v23, tr_df, gap_lo=-0.04, gap_hi=0.04)
        ev = core.eval_adapter_metrics(env_v23, core.simulate_short_slot_overlay(env_v23, pk, "C_STRICT", rt_bps=120))
        w5, wis, woos = ev["windows"]["FULL_5Y"], ev["windows"]["IS_21_24"], ev["windows"]["OOS_25_26"]
        nb_rows.append({"axis": "S3_thr_H", "param": f"thr={th}_H={hh}", "n_ad": w5["n_ad"], "missed": ev["n_missed_short"],
                        "r_is": wis["ratio_vs_base"], "r_oos": woos["ratio_vs_base"], "r_5y": w5["ratio_vs_base"], "ex3_5y": w5["ratio_ex_top3"]})

    for gh in (0.015, 0.020, 0.030, 0.040, 0.050, 0.080):
        pk = _s3_df_to_picks(env_v23, s3_map[(118, 10)], gap_lo=-0.04, gap_hi=gh)
        ev = core.eval_adapter_metrics(env_v23, core.simulate_short_slot_overlay(env_v23, pk, "C_STRICT", rt_bps=120))
        w5, wis, woos = ev["windows"]["FULL_5Y"], ev["windows"]["IS_21_24"], ev["windows"]["OOS_25_26"]
        nb_rows.append({"axis": "gap_hi", "param": f"+{gh*100:.1f}%", "n_ad": w5["n_ad"], "missed": ev["n_missed_short"],
                        "r_is": wis["ratio_vs_base"], "r_oos": woos["ratio_vs_base"], "r_5y": w5["ratio_vs_base"], "ex3_5y": w5["ratio_ex_top3"]})

    for glo in (-0.05, -0.04, -0.03, -0.02):
        pk = _s3_df_to_picks(env_v23, s3_map[(118, 10)], gap_lo=glo, gap_hi=0.04)
        ev = core.eval_adapter_metrics(env_v23, core.simulate_short_slot_overlay(env_v23, pk, "C_STRICT", rt_bps=120))
        w5, wis, woos = ev["windows"]["FULL_5Y"], ev["windows"]["IS_21_24"], ev["windows"]["OOS_25_26"]
        nb_rows.append({"axis": "gap_lo", "param": f"{glo*100:+.1f}%", "n_ad": w5["n_ad"], "missed": ev["n_missed_short"],
                        "r_is": wis["ratio_vs_base"], "r_oos": woos["ratio_vs_base"], "r_5y": w5["ratio_vs_base"], "ex3_5y": w5["ratio_ex_top3"]})

    for cap_d in (None, 1, 2, 3, 5):
        ev = core.eval_adapter_metrics(env_v23, core.simulate_short_slot_overlay(env_v23, pk_c1, "C_STRICT", rt_bps=120, max_hold_days=cap_d))
        w5, wis, woos = ev["windows"]["FULL_5Y"], ev["windows"]["IS_21_24"], ev["windows"]["OOS_25_26"]
        nb_rows.append({"axis": "max_hold", "param": str(cap_d or "NONE"), "n_ad": w5["n_ad"], "missed": ev["n_missed_short"],
                        "r_is": wis["ratio_vs_base"], "r_oos": woos["ratio_vs_base"], "r_5y": w5["ratio_vs_base"], "ex3_5y": w5["ratio_ex_top3"]})

    pd.DataFrame(c1_matrix).to_csv(OUT_DIR / "final_c1_matrix.csv", index=False)
    pd.DataFrame(nb_rows).to_csv(OUT_DIR / "final_c1_neighborhood.csv", index=False)

    # 3. Also test V22.0 (277 trades) with C1_S3_D0_ALONE & C5_TIER_BAL_T100_S3D0 before freeing env_v23
    sr_c1_120 = core.simulate_short_slot_overlay(env_v23, pk_c1, "C_STRICT", rt_bps=120)
    pk_c5, _ = sb.build_locked_picks(env_v23, pk_c1, variant="BAL", thr=100, streak_min=2, gap_lo=-0.03, gap_hi=0.015, use_s3_d0=True)
    sr_c5_120 = core.simulate_short_slot_overlay(env_v23, pk_c5, "C_STRICT", rt_bps=120)

    # 4. 2,000x Empty-Day Permutation across ALL liquid non-BJ stocks on C1 trade windows (AND random C_STRICT dates)
    rng = np.random.default_rng(20261202)
    c1_tr = sr_c1_120["ad_trades"]
    # Build liquid pool on exact entry->exit windows
    nf_dir = env_v23["nf_dir"]
    cal = env_v23["cal"]
    nf_dates = np.load(nf_dir / "dates.npy").astype("<U10")
    nf_d2i = {str(d): i for i, d in enumerate(nf_dates)}
    perm_pools = []
    for r in c1_tr.itertuples(index=False):
        et, xt = int(r.ent_t), int(r.ex_t)
        ts_nf = nf_d2i[cal[et - 1]]
        ht_t = np.asarray(np.load(nf_dir / "has_trade.npy", mmap_mode="r")[ts_nf], bool)
        tr_t = np.asarray(np.load(nf_dir / "tradable_T.npy", mmap_mode="r")[ts_nf], bool)
        st_t = np.asarray(np.load(nf_dir / "is_st.npy", mmap_mode="r")[ts_nf], bool)
        gv_t = np.asarray(np.load(nf_dir / "gov_block.npy", mmap_mode="r")[ts_nf], bool)
        dl_t = np.asarray(np.load(nf_dir / "days_listed.npy", mmap_mode="r")[ts_nf], np.float32)
        a20_t = np.asarray(np.load(nf_dir / "amt20_yi.npy", mmap_mode="r")[ts_nf], np.float32)
        ok_j = (
            env_v23["non_bj"] & ht_t & tr_t & (~st_t) & (~gv_t) & (dl_t >= 60) & (a20_t >= 2.0)
            & env_v23["ht"][et] & env_v23["buy_d"][et] & env_v23["ht"][xt] & env_v23["sell_d"][xt]
            & np.isfinite(env_v23["ao"][et]) & (env_v23["ao"][et] > 0) & np.isfinite(env_v23["ao"][xt]) & (env_v23["ao"][xt] > 0)
        )
        js = np.flatnonzero(ok_j)
        r_vec = (env_v23["ao"][xt, js].astype(np.float64) * 0.99375) / (env_v23["ao"][et, js].astype(np.float64) * 1.00575) - 1.0
        perm_pools.append(r_vec)

    obs_rets = c1_tr["ret"].to_numpy(float)
    obs_mult = float(np.prod(1.0 + obs_rets))
    obs_mean = float(np.mean(obs_rets))
    rand_mults = np.array([float(np.prod(1.0 + np.array([pv[int(rng.integers(0, len(pv)))] for pv in perm_pools]))) for _ in range(2000)])
    rand_means = np.array([float(np.mean([pv[int(rng.integers(0, len(pv)))] for pv in perm_pools])) for _ in range(2000)])

    # Random empty-spell permutation (2,000 draws of 6 random C_STRICT spells from ALL 162 V23 empty spells!)
    all_c_spells = []
    T = env_v23["T"]
    t_i = 1
    while t_i < T - 1:
        if env_v23["c_strict_mask"][t_i]:
            nxt = t_i + 1
            while nxt < T - 1 and not env_v23["st_busy"][nxt]:
                nxt += 1
            ts_nf = nf_d2i[cal[t_i - 1]]
            ht_t = np.asarray(np.load(nf_dir / "has_trade.npy", mmap_mode="r")[ts_nf], bool)
            a20_t = np.asarray(np.load(nf_dir / "amt20_yi.npy", mmap_mode="r")[ts_nf], np.float32)
            ok_j = (
                env_v23["non_bj"] & ht_t & (a20_t >= 2.0)
                & env_v23["ht"][t_i] & env_v23["buy_d"][t_i] & env_v23["ht"][nxt] & env_v23["sell_d"][nxt]
                & np.isfinite(env_v23["ao"][t_i]) & (env_v23["ao"][t_i] > 0) & np.isfinite(env_v23["ao"][nxt]) & (env_v23["ao"][nxt] > 0)
            )
            js = np.flatnonzero(ok_j)
            if len(js):
                all_c_spells.append((env_v23["ao"][nxt, js].astype(np.float64) * 0.99375) / (env_v23["ao"][t_i, js].astype(np.float64) * 1.00575) - 1.0)
            t_i = nxt
        else:
            t_i += 1
    sp_rand_mults = np.empty(2000, dtype=np.float64)
    for bi in range(2000):
        chosen = rng.choice(len(all_c_spells), size=len(c1_tr), replace=False)
        sp_rand_mults[bi] = float(np.prod([1.0 + all_c_spells[idx][int(rng.integers(0, len(all_c_spells[idx])))] for idx in chosen]))

    # 5. Truncation subprocess check
    out_raw = subprocess.check_output([sys.executable, str(Path(__file__)), "--trunc-worker"], text=True)
    tr_data = json.loads(out_raw.strip().splitlines()[-1])
    T_tr = int(tr_data["T"])
    max_diff_c1 = float(np.max(np.abs(sr_c1_120["daily_ret"][:T_tr] - np.array(tr_data["configs"]["C1_S3_D0_ALONE"]["daily_ret"]))))
    max_diff_c5 = float(np.max(np.abs(sr_c5_120["daily_ret"][:T_tr] - np.array(tr_data["configs"]["C5_TIER_BAL_T100_S3D0"]["daily_ret"]))))

    # Free V23 env and test V22 env separately to keep Peak RSS < 1500 MB
    kline_c1 = s8._verify_kline(c1_tr)
    static_res = s8._static_audit()
    del env_v23, pk_c1, pk_c5
    gc.collect()

    env_v22 = core.load_adapter_env("V22")
    pk_v22_c1 = _s3_df_to_picks(env_v22, s3_map[(118, 10)], gap_lo=-0.04, gap_hi=0.04)
    ev_v22_c1_120 = core.eval_adapter_metrics(env_v22, core.simulate_short_slot_overlay(env_v22, pk_v22_c1, "C_STRICT", rt_bps=120))
    ev_v22_c1_30 = core.eval_adapter_metrics(env_v22, core.simulate_short_slot_overlay(env_v22, pk_v22_c1, "C_STRICT", rt_bps=30))

    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_rss_mb": core.peak_rss_mb(),
        "truncation_20241231": {
            "trunc_T": T_tr, "trunc_rss_mb": tr_data["rss_mb"],
            "c1_max_abs_diff": max_diff_c1, "c5_max_abs_diff": max_diff_c5,
            "passed": (max_diff_c1 < 1e-10 and max_diff_c5 < 1e-10),
        },
        "permutation_2000": {
            "same_dates_obs_mult": round(obs_mult, 4), "same_dates_rand_p50": round(float(np.median(rand_mults)), 4),
            "same_dates_p": round(float((rand_mults >= obs_mult).mean()), 4),
            "random_empty_spells_rand_p50": round(float(np.median(sp_rand_mults)), 4),
            "random_empty_spells_p": round(float((sp_rand_mults >= obs_mult).mean()), 4),
        },
        "kline_reconcile_c1": kline_c1,
        "static_audit": static_res,
        "v22_ref_c1_120bps": {
            "n_ad": ev_v22_c1_120["windows"]["FULL_5Y"]["n_ad"],
            "r_is": ev_v22_c1_120["windows"]["IS_21_24"]["ratio_vs_base"],
            "r_oos": ev_v22_c1_120["windows"]["OOS_25_26"]["ratio_vs_base"],
            "r_5y": ev_v22_c1_120["windows"]["FULL_5Y"]["ratio_vs_base"],
            "ex3_5y": ev_v22_c1_120["windows"]["FULL_5Y"]["ratio_ex_top3"],
        },
        "v22_ref_c1_30bps": {
            "r_is": ev_v22_c1_30["windows"]["IS_21_24"]["ratio_vs_base"],
            "r_oos": ev_v22_c1_30["windows"]["OOS_25_26"]["ratio_vs_base"],
            "r_5y": ev_v22_c1_30["windows"]["FULL_5Y"]["ratio_vs_base"],
        },
    }
    (OUT_DIR / "final_6gates_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== C1 Matrix ===")
    print(pd.DataFrame(c1_matrix).to_string(index=False))
    print("\n=== C1 Neighborhood ===")
    print(pd.DataFrame(nb_rows).to_string(index=False))
    print("\n=== Final 6-Gate Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    if "--trunc-worker" in sys.argv:
        _trunc_worker()
    else:
        main()
