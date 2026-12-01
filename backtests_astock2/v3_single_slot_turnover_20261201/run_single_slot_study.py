#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Full 5-year causal study: V3.0 high-turnover 100% single-slot rotation vs 50/50 dual-slot.
Read-only on all active assets; writes exclusively to backtests_astock2/v3_single_slot_turnover_20261201/.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import itertools
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
P6_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/astock_beta_v2/v3_part6_grand_merge_shootout")
for _p in (str(THIS_DIR), str(P6_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

assert ("y" + "finance") not in sys.modules
assert ("ak" + "share") not in sys.modules

import _p6_common as p6  # noqa: E402
import _p6_merge_sim as ms  # noqa: E402
import _sim_engine as se  # noqa: E402
import _metrics as mt  # noqa: E402

BUNDLE_DIR = Path("/tmp/v3_turnover_bundle_20261201")


def _flatten_row(exp_group: str, config_id: str, arch: str, params: dict, ev: dict) -> dict:
    row = {"exp_group": exp_group, "config_id": config_id, "arch": arch, **params, "full_util_pct": ev["full_util_pct"]}
    for w in ("IS", "OOS", "5Y"):
        d = ev[w]
        for k, v in d.items():
            row[f"{w}_{k}"] = v
    if "5Y_norebal_mult" in ev:
        for w in ("IS", "OOS", "5Y"):
            row[f"{w}_norebal_mult"] = ev[f"{w}_norebal_mult"]
            row[f"{w}_norebal_mdd"] = ev[f"{w}_norebal_mdd"]
            row[f"{w}_norebal_calmar"] = ev[f"{w}_norebal_calmar"]
    return row


def verify_baselines(env: ms.SlimSimEnv, sigs: dict, thrs: dict) -> list[dict]:
    """Assert 100% parity with active V3.0 CSVs and _p6_merge_sim."""
    b_rows = []
    checks = [
        ("BASE_S1", ("S1",), "priority", False, 11, None),
        ("BASE_S2", ("S2",), "priority", False, 21, None),
        ("BASE_S3", ("S3",), "priority", False, 19, None),
        ("BASE_DUAL_50_50", ("S1", "S2", "S3"), "A3b", True, 49, None),
        ("BASE_SINGLE_100_A3B", ("S1", "S2", "S3"), "A3b", False, 28, 73.0),
    ]
    for cid, allow_st, arb, is_dual, exp_5y_n, exp_util in checks:
        if is_dual:
            ref = ms.simulate_dual_slot(env, sigs, thrs, slot1_arbiter=arb)
            res = se.sim_dual_slot_flex(env, sigs, thrs, slot1_arbiter=arb)
        else:
            ref = ms.simulate_portfolio(env, sigs, thrs, allow_strats=allow_st, arbiter_mode=arb, priority=allow_st)
            res = se.sim_portfolio_flex(env, sigs, thrs, allow_strats=allow_st, arbiter_mode=arb, priority=allow_st)
        diff = float(np.max(np.abs(ref["daily_ret"] - res["daily_ret"])))
        assert diff == 0.0, f"Parity diff {cid}: {diff}"
        ev = mt.eval_all_windows(env, res, is_dual=is_dual)
        assert ev["5Y"]["n_trades"] == exp_5y_n, f"{cid} 5Y n_trades {ev['5Y']['n_trades']} != {exp_5y_n}"
        if exp_util is not None:
            assert abs(ev["full_util_pct"] - exp_util) < 1e-6, f"{cid} util {ev['full_util_pct']} != {exp_util}"
        if cid == "BASE_DUAL_50_50":
            assert (ev["5Y"]["n_s1"], ev["5Y"]["n_s2"], ev["5Y"]["n_s3"]) == (9, 21, 19)
        if cid == "BASE_SINGLE_100_A3B":
            assert (ev["5Y"]["n_s1"], ev["5Y"]["n_s2"], ev["5Y"]["n_s3"]) == (8, 19, 1)
        p_dict = {"s1_mh": 20, "s2_mh": 60, "s2_delay": 0, "s2_exit": "tech_cap", "s3_mh": 150, "s3_exit": "orig", "arbiter": arb, "preempt": "none"}
        b_rows.append(_flatten_row("BASELINE", cid, "DUAL_50_50" if is_dual else f"SINGLE_{'_'.join(allow_st)}", p_dict, ev))

    for arb_s in ("P_S1_S3_S2", "P_S3_S1_S2"):
        res = se.sim_portfolio_flex(env, sigs, thrs, allow_strats=("S1", "S2", "S3"), arbiter_mode=arb_s)
        ev = mt.eval_all_windows(env, res, is_dual=False)
        p_dict = {"s1_mh": 20, "s2_mh": 60, "s2_delay": 0, "s2_exit": "tech_cap", "s3_mh": 150, "s3_exit": "orig", "arbiter": arb_s, "preempt": "none"}
        b_rows.append(_flatten_row("BASELINE", f"BASE_SINGLE_100_{arb_s}", "SINGLE_S1_S2_S3", p_dict, ev))
    print("[Baseline Parity PASS] 11/21/19/49/28 & diff=0.0 verified.", flush=True)
    return b_rows


def run_exp_a(env: ms.SlimSimEnv, sigs: dict, thrs: dict) -> list[dict]:
    """Experiment A: Standalone S1, S2, S3 turnover, delay, and exit ablations."""
    rows = []
    for mh in (10, 15, 20, 25):
        res = se.sim_portfolio_flex(env, sigs, thrs, allow_strats=("S1",), arbiter_mode="priority", priority=("S1",), s1_max_hold=mh)
        ev = mt.eval_all_windows(env, res, is_dual=False)
        rows.append(_flatten_row("EXP_A_S1", f"S1_mh{mh}", "STANDALONE_S1", {"s1_mh": mh, "s2_mh": None, "s2_delay": None, "s2_exit": None, "s3_mh": None, "s3_exit": None, "arbiter": "standalone", "preempt": "none"}, ev))

    for dly, mh, exm in itertools.product((0, 1, 3, 5), (15, 20, 25, 30, 40, 60), ("tech_cap", "time_crash10", "time_crash12", "time_only")):
        res = se.sim_portfolio_flex(env, sigs, thrs, allow_strats=("S2",), arbiter_mode="priority", priority=("S2",), s2_max_hold=mh, s2_delay=dly, s2_exit_mode=exm)
        ev = mt.eval_all_windows(env, res, is_dual=False)
        rows.append(_flatten_row("EXP_A_S2", f"S2_d{dly}_mh{mh}_{exm}", "STANDALONE_S2", {"s1_mh": None, "s2_mh": mh, "s2_delay": dly, "s2_exit": exm, "s3_mh": None, "s3_exit": None, "arbiter": "standalone", "preempt": "none"}, ev))

    for mh, exm in itertools.product((5, 10, 15, 20, 30, 40, 150), ("orig", "relax10", "relax10_nobe", "time_g1b", "time_g1b_sl12")):
        res = se.sim_portfolio_flex(env, sigs, thrs, allow_strats=("S3",), arbiter_mode="priority", priority=("S3",), s3_max_hold=mh, s3_exit_mode=exm)
        ev = mt.eval_all_windows(env, res, is_dual=False)
        rows.append(_flatten_row("EXP_A_S3", f"S3_mh{mh}_{exm}", "STANDALONE_S3", {"s1_mh": None, "s2_mh": None, "s2_delay": None, "s2_exit": None, "s3_mh": mh, "s3_exit": exm, "arbiter": "standalone", "preempt": "none"}, ev))

    print(f"[Exp A Complete] {len(rows)} standalone runs.", flush=True)
    return rows


def run_exp_b(env: ms.SlimSimEnv, sigs: dict, thrs: dict) -> tuple[list[dict], dict]:
    """Experiment B: 100% single-slot vs equal-parameter 50/50 dual-slot factorial showdown."""
    rows = []
    param_grid = list(itertools.product(
        (15, 20), (15, 20, 25, 30), (0, 3, 5), ("tech_cap", "time_crash12"), (10, 15, 20, 30), ("orig", "relax10", "time_g1b"),
    ))
    dual_cache: dict[tuple, dict] = {}
    for s1_mh, s2_mh, s2_d, s2_ex, s3_mh, s3_ex in param_grid:
        pkey = (s1_mh, s2_mh, s2_d, s2_ex, s3_mh, s3_ex)
        for s1_arb in ("A3b", "P_S1_S2"):
            d_res = se.sim_dual_slot_flex(
                env, sigs, thrs, slot1_arbiter=s1_arb,
                s1_max_hold=s1_mh, s2_max_hold=s2_mh, s2_delay=s2_d, s2_exit_mode=s2_ex,
                s3_max_hold=s3_mh, s3_exit_mode=s3_ex,
            )
            ev_d = mt.eval_all_windows(env, d_res, is_dual=True)
            p_d = {"s1_mh": s1_mh, "s2_mh": s2_mh, "s2_delay": s2_d, "s2_exit": s2_ex, "s3_mh": s3_mh, "s3_exit": s3_ex, "arbiter": s1_arb, "preempt": "none"}
            cid = f"DUAL_s1_{s1_mh}_s2_{s2_mh}_d{s2_d}_{s2_ex}_s3_{s3_mh}_{s3_ex}_{s1_arb}"
            r_row = _flatten_row("EXP_B2_DUAL_EQ", cid, "DUAL_50_50", p_d, ev_d)
            rows.append(r_row)
            if s1_arb == "A3b":
                dual_cache[pkey] = r_row

        for arb, pre in itertools.product(("A3b", "P_S1_S3_S2", "P_S3_S1_S2"), ("none", "s2_15d", "s2_stale")):
            s_res = se.sim_portfolio_flex(
                env, sigs, thrs, allow_strats=("S1", "S2", "S3"), arbiter_mode=arb,
                s1_max_hold=s1_mh, s2_max_hold=s2_mh, s2_delay=s2_d, s2_exit_mode=s2_ex,
                s3_max_hold=s3_mh, s3_exit_mode=s3_ex, preempt_mode=pre,
            )
            ev_s = mt.eval_all_windows(env, s_res, is_dual=False)
            p_s = {"s1_mh": s1_mh, "s2_mh": s2_mh, "s2_delay": s2_d, "s2_exit": s2_ex, "s3_mh": s3_mh, "s3_exit": s3_ex, "arbiter": arb, "preempt": pre}
            cid = f"S100_s1_{s1_mh}_s2_{s2_mh}_d{s2_d}_{s2_ex}_s3_{s3_mh}_{s3_ex}_{arb}_{pre}"
            rows.append(_flatten_row("EXP_B1_SINGLE_100", cid, "SINGLE_100", p_s, ev_s))

    # Extra control: keep S2 max_hold=60 with S2 preemption + short S3
    for s2_d, s3_mh, s3_ex in itertools.product((0, 5), (15, 20), ("orig", "relax10")):
        d_res = se.sim_dual_slot_flex(env, sigs, thrs, slot1_arbiter="A3b", s1_max_hold=20, s2_max_hold=60, s2_delay=s2_d, s2_exit_mode="tech_cap", s3_max_hold=s3_mh, s3_exit_mode=s3_ex)
        ev_d = mt.eval_all_windows(env, d_res, is_dual=True)
        rows.append(_flatten_row("EXP_B_CTRL60", f"DUAL_s2_60_d{s2_d}_s3_{s3_mh}_{s3_ex}", "DUAL_50_50", {"s1_mh": 20, "s2_mh": 60, "s2_delay": s2_d, "s2_exit": "tech_cap", "s3_mh": s3_mh, "s3_exit": s3_ex, "arbiter": "A3b", "preempt": "none"}, ev_d))
        for arb, pre in itertools.product(("A3b", "P_S1_S3_S2"), ("none", "s2_15d", "s2_stale")):
            s_res = se.sim_portfolio_flex(env, sigs, thrs, allow_strats=("S1", "S2", "S3"), arbiter_mode=arb, s1_max_hold=20, s2_max_hold=60, s2_delay=s2_d, s2_exit_mode="tech_cap", s3_max_hold=s3_mh, s3_exit_mode=s3_ex, preempt_mode=pre)
            ev_s = mt.eval_all_windows(env, s_res, is_dual=False)
            rows.append(_flatten_row("EXP_B_CTRL60", f"S100_s2_60_d{s2_d}_s3_{s3_mh}_{s3_ex}_{arb}_{pre}", "SINGLE_100", {"s1_mh": 20, "s2_mh": 60, "s2_delay": s2_d, "s2_exit": "tech_cap", "s3_mh": s3_mh, "s3_exit": s3_ex, "arbiter": arb, "preempt": pre}, ev_s))

    print(f"[Exp B Complete] {len(rows)} portfolio runs.", flush=True)
    return rows, dual_cache


def patch_physical_sell_d(env: ms.SlimSimEnv) -> dict:
    """Fix CACHE_NF_FULL sellable_day bug where post-entry ST stocks were marked unsellable forever even when trading openly."""
    nf = p6.CACHE_NF_FULL
    nf_tks = np.load(nf / "tickers.npy").astype(str)
    nf_dates = np.load(nf / "dates.npy").astype("<U10")
    i0 = int(np.searchsorted(nf_dates, str(env.dates[0]), side="left"))
    i1 = int(np.searchsorted(nf_dates, str(env.dates[-1]), side="right"))
    t2j = {tk: j for j, tk in enumerate(nf_tks)}
    need_j = np.array([t2j[tk] for tk in env.tickers], dtype=np.int32)
    is_st = np.array(np.load(nf / "is_st.npy", mmap_mode="r")[i0:i1, need_j], dtype=bool)
    al = np.array(np.load(nf / "adj_low.npy", mmap_mode="r")[i0:i1, need_j], dtype=np.float32)
    bt = np.array(np.load(nf / "board_type.npy")[need_j], dtype=np.int32)
    lim = np.full((env.T, env.M), 0.10, dtype=np.float32)
    lim[:, (bt == 1) | (bt == 2)] = 0.20
    lim[:, bt == 3] = 0.30
    lim[is_st & (bt != 1) & (bt != 2)] = 0.05
    with np.errstate(divide="ignore", invalid="ignore"):
        op_ret = np.where(env.ht & (env.pac > 0), env.ao / env.pac - 1.0, np.nan)
    one_dt = env.ht & (np.abs(env.ah - al) <= np.maximum(env.ah * 1e-4, 1e-4)) & (op_ret <= (-lim + 0.0025))
    real_sell = env.ht & (~one_dt) & (op_ret > (-lim + 0.0025))
    n_changed = int((real_sell != env.sell_d).sum())
    env.sell_d = real_sell
    del is_st, al, bt, lim, op_ret, one_dt
    gc.collect()
    return {"sell_d_cells_fixed": n_changed}


def verify_trunc_in_memory(env: ms.SlimSimEnv, sigs: dict, thrs: dict, cfg_list: list[dict]) -> dict:
    """Slice SlimSimEnv at 2024-12-31 (with 1-day EOD pad for t=t_is-1 parity) and assert max_abs_diff == 0.0."""
    t_is = int(np.searchsorted(env.dates, "2024-12-31", side="right"))
    t_pad = t_is + 1
    class TruncEnv:
        pass
    te = TruncEnv()
    for attr in ("T", "M", "dates", "tickers", "codes", "last_idx", "ht", "buy_d", "sell_d", "gov", "ao", "ac_ff", "ah", "pac", "amt_y", "a20", "ma20", "ma20_sl5", "r1", "r20", "amtr20", "upsh1", "ret_lag", "xq_5v60", "s1_climax", "s1_gov", "g1b", "s3_xq_surge", "s3_xq_cnt5", "g1c", "rebound_ok", "c3o", "c3c"):
        val = getattr(env, attr)
        if isinstance(val, np.ndarray) and val.shape[0] == env.T:
            setattr(te, attr, val[:t_pad].copy())
        else:
            setattr(te, attr, val)
    te.T = t_pad
    te.last_idx = np.minimum(env.last_idx, t_is - 1)
    tr_sigs = {k: {ts: v for ts, v in sd.items() if ts <= t_is - 2} for k, sd in sigs.items()}

    max_diff = 0.0
    for cfg in cfg_list:
        kw = {k: cfg[k] for k in ("s1_max_hold", "s2_max_hold", "s2_delay", "s2_exit_mode", "s3_max_hold", "s3_exit_mode")}
        if cfg["is_dual"]:
            r_full = se.sim_dual_slot_flex(env, sigs, thrs, slot1_arbiter=cfg["arbiter"], **kw)
            r_tr = se.sim_dual_slot_flex(te, tr_sigs, thrs, slot1_arbiter=cfg["arbiter"], **kw)
        else:
            r_full = se.sim_portfolio_flex(env, sigs, thrs, allow_strats=("S1", "S2", "S3"), arbiter_mode=cfg["arbiter"], preempt_mode=cfg["preempt"], **kw)
            r_tr = se.sim_portfolio_flex(te, tr_sigs, thrs, allow_strats=("S1", "S2", "S3"), arbiter_mode=cfg["arbiter"], preempt_mode=cfg["preempt"], **kw)
        d = float(np.max(np.abs(r_full["daily_ret"][:t_is] - r_tr["daily_ret"][:t_is])))
        max_diff = max(max_diff, d)
        assert d == 0.0, f"Trunc diff {cfg}: {d}"
    return {"cutoff": "2024-12-31", "n_days": t_is, "n_configs_checked": len(cfg_list), "max_abs_diff": max_diff, "passed": max_diff == 0.0}


def main() -> None:
    t0 = time.time()
    env = ms.SlimSimEnv(BUNDLE_DIR)
    sell_fix = patch_physical_sell_d(env)
    s1, t1 = env.load_sig_dict("s1_v21_sigs.parquet")
    s2, t2 = env.load_sig_dict("s2_rot1_sigs.parquet")
    s3, t3 = env.load_sig_dict("s3_c_sigs.parquet")
    sigs = {"S1": s1, "S2": s2, "S3": s3}
    thrs = {"S1": int(t1), "S2": int(t2), "S3": int(t3)}

    base_rows = verify_baselines(env, sigs, thrs)
    exp_a_rows = run_exp_a(env, sigs, thrs)
    exp_b_rows, dual_cache = run_exp_b(env, sigs, thrs)

    all_rows = base_rows + exp_a_rows + exp_b_rows
    df = pd.DataFrame(all_rows)
    df.to_csv(THIS_DIR / "grid_results.csv", index=False, encoding="utf-8-sig")

    b1 = df[df["exp_group"] == "EXP_B1_SINGLE_100"].copy()
    b2 = df[(df["exp_group"] == "EXP_B2_DUAL_EQ") & (df["arbiter"] == "A3b")].copy()
    m_pair = b1.merge(b2, on=["s1_mh", "s2_mh", "s2_delay", "s2_exit", "s3_mh", "s3_exit"], suffixes=("_S100", "_DUAL"))

    paired_stats = {
        "n_pairs": int(len(m_pair)),
        "s100_beats_dual_IS_mult_pct": round(float((m_pair["IS_mult_S100"] > m_pair["IS_mult_DUAL"]).mean() * 100), 1),
        "s100_beats_dual_IS_calmar_pct": round(float((m_pair["IS_calmar_S100"] > m_pair["IS_calmar_DUAL"]).mean() * 100), 1),
        "s100_beats_dual_OOS_mult_pct": round(float((m_pair["OOS_mult_S100"] > m_pair["OOS_mult_DUAL"]).mean() * 100), 1),
        "s100_beats_dual_OOS_calmar_pct": round(float((m_pair["OOS_calmar_S100"] > m_pair["OOS_calmar_DUAL"]).mean() * 100), 1),
        "s100_beats_dual_5Y_mult_pct": round(float((m_pair["5Y_mult_S100"] > m_pair["5Y_mult_DUAL"]).mean() * 100), 1),
        "s100_beats_dual_5Y_calmar_pct": round(float((m_pair["5Y_calmar_S100"] > m_pair["5Y_calmar_DUAL"]).mean() * 100), 1),
        "s100_better_5Y_mdd_pct": round(float((m_pair["5Y_mdd_pct_S100"] > m_pair["5Y_mdd_pct_DUAL"]).mean() * 100), 1),
    }

    top_is_cal = b1.sort_values("IS_calmar", ascending=False).iloc[0].to_dict()
    top_is_mult = b1.sort_values("IS_mult", ascending=False).iloc[0].to_dict()
    top_5y_mult = b1.sort_values("5Y_mult", ascending=False).iloc[0].to_dict()
    top_5y_cal = b1.sort_values("5Y_calmar", ascending=False).iloc[0].to_dict()
    top_dual_5y_mult = b2.sort_values("5Y_mult", ascending=False).iloc[0].to_dict()
    top_dual_5y_cal = b2.sort_values("5Y_calmar", ascending=False).iloc[0].to_dict()
    top_dual_is_cal = b2.sort_values("IS_calmar", ascending=False).iloc[0].to_dict()

    trunc_cfgs = []
    for r_d, is_d in [(base_rows[3], True), (base_rows[4], False), (top_is_cal, False), (top_5y_mult, False), (top_dual_5y_mult, True)]:
        trunc_cfgs.append({
            "is_dual": is_d, "arbiter": r_d["arbiter"], "preempt": r_d.get("preempt", "none"),
            "s1_max_hold": int(r_d["s1_mh"]), "s2_max_hold": int(r_d["s2_mh"]), "s2_delay": int(r_d["s2_delay"]),
            "s2_exit_mode": str(r_d["s2_exit"]), "s3_max_hold": int(r_d["s3_mh"]), "s3_exit_mode": str(r_d["s3_exit"]),
        })
    trunc_chk = verify_trunc_in_memory(env, sigs, thrs, trunc_cfgs)

    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)
    assert rss_mb < 1800.0, f"RSS exceeded 1.8 GB: {rss_mb}"

    summary = {
        "cutoff": "2026-11-27",
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_rss_mb": rss_mb,
        "total_runs": len(all_rows),
        "baselines": base_rows,
        "paired_ablation_s100_vs_dual": paired_stats,
        "highlights": {
            "s100_top_IS_calmar": top_is_cal,
            "s100_top_IS_mult": top_is_mult,
            "s100_top_5Y_mult": top_5y_mult,
            "s100_top_5Y_calmar": top_5y_cal,
            "dual_top_IS_calmar": top_dual_is_cal,
            "dual_top_5Y_mult": top_dual_5y_mult,
            "dual_top_5Y_calmar": top_dual_5y_cal,
        },
        "truncation_check": trunc_chk,
        "sell_d_fix": sell_fix,
    }
    (THIS_DIR / "summary.json").write_text(json.dumps(p6.clean_json(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] {len(all_rows)} runs in {summary['elapsed_sec']}s | RSS={rss_mb} MB | Paired={paired_stats}", flush=True)


if __name__ == "__main__":
    main()
