#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step4_final_audit_and_artifacts.py
Memory-lean (< 1500 MB RSS) complete verification, 6-gate audit, Path 1/HOLD_TO_EXIT missed-trade
accounting, ex_best_spell robustness, and generation of summary.json & postmortem_findings.json.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules
assert "akshare" not in sys.modules

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock2/v32_short_slump_regime_switch_20261202"
ADAPT_DIR = SIM / "backtests_astock2/v32_short_term_seamless_adapter_20261202"
PRICE_DIR = SIM / "data/cn_hk_price_db"
BD_FULL = Path("/tmp/v3_refine_bundle_full")
BD_TRUNC = Path("/tmp/v3_refine_bundle_trunc")

sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(ADAPT_DIR))
sys.path.insert(0, str(SIM / "backtests_astock2/v32_overnight_grand_audit_20261202"))

import _adapter_sim_core as core  # noqa: E402
import _v32_sim_engine as vs  # noqa: E402
from step2a_is_slump_and_v32 import build_exogenous_regime_features  # noqa: E402
from step2c_is_calibrate_and_compare import compute_exogenous_masks, merge_picks_priority  # noqa: E402
from step2d_is_engine2_and_stacking import build_high_precision_slowbull_picks  # noqa: E402
from step2e_is_finalize_candidates import sim_hold_to_exit_exact  # noqa: E402


def build_wave_picks_fast(
    env: dict,
    v3_dates: list[str],
    trades_df: pd.DataFrame,
    max_day_offset: int = 5,
    regime_mask: np.ndarray | None = None,
    gap_lo: float = -0.04,
    gap_hi: float = 0.04,
    allowed_strats: tuple[str, ...] = ("S1", "S2", "S3", "S4"),
) -> dict[int, list[dict]]:
    """Fast wave pick builder without keeping V3.2 ctx in memory."""
    picks: dict[int, list[dict]] = {}
    T_v3 = len(v3_dates)
    for tr in trades_df.itertuples(index=False):
        st = str(tr.orig_strat)
        if st not in allowed_strats:
            continue
        c6 = str(tr.code).zfill(6)
        j_ad = env["c2j"].get(c6, -1)
        if j_ad < 0:
            continue
        ent_v3 = int(tr.ent_t)
        ex_v3 = int(tr.ex_t)
        for d in range(0, max_day_offset + 1):
            t_v3 = ent_v3 + d
            if d > 0 and t_v3 >= ex_v3:
                break
            if t_v3 >= T_v3:
                break
            ds = v3_dates[t_v3]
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
                "strat": st, "slice_tag": f"{st}_D{d}",
                "day_offset": d, "score": float(tr.score),
                "v3_exit_date": str(tr.exit_date),
            })
    return picks


def extract_v32_lean(nf_dir: Path, bundle_dir: Path, cal: list[str], cutoff_str: str | None = None) -> dict:
    """Load V3.2 context, extract trades + aligned daily stream, and immediately free ctx!"""
    ctx = vs.load_v32_context(nf_dir, bundle_dir, cutoff_str=cutoff_str)
    v3_dates = [str(d) for d in ctx["env"].dates]
    v3_d2i = {d: i for i, d in enumerate(v3_dates)}
    idx_align = np.array([v3_d2i[d] for d in cal], dtype=np.int32)

    r_merge, _ = vs.sim_v32(ctx, strat_spec=vs.V32_SPEC, mode="PURE_TIME_NO_SL",
                            arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", swap_fams=(), s5a_mode="skip")
    r_s3a, _ = vs.sim_v32(ctx, strat_spec={"S3": vs.V32_SPEC["S3"]}, mode="PURE_TIME_NO_SL",
                          arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", swap_fams=(), s5a_mode="skip")
    dr_v3_b = r_merge["daily_ret"][idx_align].copy()
    dr_v3_b[0] = 0.0
    out = {
        "v3_dates": v3_dates,
        "tr_merge": r_merge["trades"].copy(),
        "tr_s3a": r_s3a["trades"].copy(),
        "dr_v3_b": dr_v3_b,
    }
    del ctx, r_merge, r_s3a
    gc.collect()
    return out


def _trunc_worker() -> None:
    env_tr = core.load_adapter_env("V23", cutoff_str="2024-12-31")
    cal_tr = env_tr["cal"]
    # Extract V3.2 first? Note env_tr is only ~350MB on trunc, total < 1300MB
    v3_tr = extract_v32_lean(core.NF_TRUNC, BD_TRUNC, cal_tr, cutoff_str="2024-12-31")
    exo = build_exogenous_regime_features(cal_tr, cutoff_str="2024-12-31")
    masks = compute_exogenous_masks(exo)
    pk_c1 = build_wave_picks_fast(env_tr, v3_tr["v3_dates"], v3_tr["tr_s3a"], 0, None, allowed_strats=("S3",))
    pk_m2 = build_wave_picks_fast(env_tr, v3_tr["v3_dates"], v3_tr["tr_merge"], 5, masks["EXO3_NB_ANY"])
    pk_m5 = merge_picks_priority(pk_c1, pk_m2)
    pk_m6 = merge_picks_priority(pk_c1, build_wave_picks_fast(env_tr, v3_tr["v3_dates"], v3_tr["tr_merge"], 5, masks["EXO3_NB_G1B"]))
    pk_m7 = merge_picks_priority(pk_c1, build_wave_picks_fast(env_tr, v3_tr["v3_dates"], v3_tr["tr_merge"], 7, masks["EXO3_NB_ANY"]))

    out = {}
    for nm, pk in [("REF_C1", pk_c1), ("M2_D5", pk_m2), ("M5_D5", pk_m5), ("M6_G1B_D5", pk_m6), ("M7_D7", pk_m7)]:
        sr = core.simulate_short_slot_overlay(env_tr, pk, entry_mode="C_STRICT", rt_bps=120)
        tr = sr["ad_trades"]
        closed = [
            [str(r.entry_date), str(r.exit_date), str(r.code), round(float(r.ret), 6)]
            for r in tr[(tr["exit_date"] <= "2024-12-31") & (tr["exit_reason"] != "HOLDING_OPEN_EOD")].itertuples(index=False)
        ] if not tr.empty else []
        out[nm] = {"daily_ret": [float(x) for x in sr["daily_ret"]], "closed": closed}
    mask_sums = {k: [bool(x) for x in masks[k]] for k in ("EXO3_NB_ANY", "EXO3_NB_G1B", "EXO2_NB_ANY")}
    print(json.dumps({"T": env_tr["T"], "rss_mb": core.peak_rss_mb(), "configs": out, "masks": mask_sums}))


def _static_audit() -> dict:
    bad_pat = re.compile(r"\b(import\s+yfinance|yfinance|akshare|pe_ttm|pb_mrq|roe|roic|eps|fcf|peg|dividend_yield)\b", re.I)
    hits = []
    for pyf in sorted(OUT_DIR.glob("*.py")):
        txt = pyf.read_text(encoding="utf-8")
        for i, line in enumerate(txt.splitlines(), 1):
            if "assert" in line or "bad_pat" in line or line.strip().startswith("#"):
                continue
            m = bad_pat.search(line)
            if m:
                hits.append(f"{pyf.name}:{i}:{m.group(0)}")
    return {"checked_files": len(list(OUT_DIR.glob("*.py"))), "hits": hits, "passed": len(hits) == 0}


def compute_ex_best_spell(tdf: pd.DataFrame, mask: np.ndarray, cal: list[str], ratio_5y: float) -> dict:
    """Compute ratio_5y after stripping ALL trades entered during the single best continuous slump spell."""
    if tdf.empty:
        return {"best_spell": None, "best_spell_mult": 1.0, "ratio_ex_best_spell": round(ratio_5y, 4)}
    # Identify continuous spells in mask
    spells = []
    i, T = 0, len(mask)
    while i < T:
        if mask[i]:
            j = i
            while j < T and mask[j]:
                j += 1
            spells.append((cal[i], cal[j - 1], j - i))
            i = j
        else:
            i += 1
    best_sp = None
    best_m = 1.0
    for s0, s1, dlen in spells:
        sub = tdf[(tdf["entry_date"] >= s0) & (tdf["entry_date"] <= s1)]
        if not sub.empty:
            m = float(np.prod(1.0 + sub["ret"].to_numpy(float)))
            if m > best_m:
                best_m = m
                best_sp = {"start": s0, "end": s1, "days": dlen, "n_trades": len(sub), "mult": round(m, 4)}
    return {
        "best_spell": best_sp,
        "best_spell_mult": round(best_m, 4),
        "ratio_ex_best_spell": round(ratio_5y / max(best_m, 1e-12), 4),
    }


def main() -> None:
    t0 = time.time()
    # Step A: Load cal first, extract V3.2 leanly and IMMEDIATELY free ctx BEFORE loading full NF arrays in env!
    cb = pd.read_parquet(core.CACHE_DIR / "cal_benchmarks.parquet")
    cal = [str(d)[:10] for d in cb["date"]]
    v3_data = extract_v32_lean(core.NF_FULL, BD_FULL, cal, cutoff_str=None)
    pa.default_memory_pool().release_unused()
    print(f"[Step4] V3.2 extracted & freed | RSS={core.peak_rss_mb()} MB", flush=True)

    # Step B: Now load V23 full env
    env = core.load_adapter_env("V23")
    exo = build_exogenous_regime_features(cal, cutoff_str="2026-11-16")
    masks = compute_exogenous_masks(exo)
    is_m = env["cal_arr"] <= "2024-12-31"
    oos_m = env["cal_arr"] >= "2025-01-01"
    tr23_df = pd.read_parquet(core.CACHE_DIR / "v23_trades.parquet")

    v3_dates = v3_data["v3_dates"]
    tr_merge = v3_data["tr_merge"]
    tr_s3a = v3_data["tr_s3a"]
    dr_v3_b = v3_data["dr_v3_b"]

    pk_c1 = build_wave_picks_fast(env, v3_dates, tr_s3a, 0, None, allowed_strats=("S3",))
    pk_m1 = build_wave_picks_fast(env, v3_dates, tr_merge, 3, masks["EXO3_NB_ANY"])
    pk_m2 = build_wave_picks_fast(env, v3_dates, tr_merge, 5, masks["EXO3_NB_ANY"])
    pk_m3 = build_wave_picks_fast(env, v3_dates, tr_merge, 5, masks["EXO3_NB_G1B"])
    pk_m4 = merge_picks_priority(pk_c1, pk_m1)
    pk_m5 = merge_picks_priority(pk_c1, pk_m2)
    pk_m6 = merge_picks_priority(pk_c1, pk_m3)
    pk_m7 = merge_picks_priority(pk_c1, build_wave_picks_fast(env, v3_dates, tr_merge, 7, masks["EXO3_NB_ANY"]))
    pk_m8 = merge_picks_priority(pk_c1, build_wave_picks_fast(env, v3_dates, tr_merge, 5, masks["EXO2_NB_ANY"]))
    pk_sb, _ = build_high_precision_slowbull_picks(env, masks["EXO3_NB_ANY"], thr=106)
    pk_s3_d5 = build_wave_picks_fast(env, v3_dates, tr_merge, 5, masks["EXO3_NB_ANY"], allowed_strats=("S3",))
    pk_s3_stack_diag = merge_picks_priority(pk_c1, pk_s3_d5)

    configs = {
        "REF_C1_S3_D0_ALONE": pk_c1,
        "M1_E1_EXO3_ANY_D0_3": pk_m1,
        "M2_E1_EXO3_ANY_D0_5": pk_m2,
        "M3_E1_EXO3_G1B_D0_5": pk_m3,
        "M4_STACK_C1_EXO3_ANY_D0_3": pk_m4,
        "M5_STACK_C1_EXO3_ANY_D0_5": pk_m5,
        "M6_STACK_C1_EXO3_G1B_D0_5": pk_m6,
        "M7_STACK_C1_EXO3_ANY_D0_7": pk_m7,
        "M8_STACK_C1_EXO2_ANY_D0_5": pk_m8,
        "M9_E2_SB_T106_EXO3_ANY": pk_sb,
        "M10_STACK_C1_SB_T106_EXO3_ANY": merge_picks_priority(pk_c1, pk_sb),
        "DIAG_S3_ONLY_EXO3_D0_5": pk_s3_d5,
        "DIAG_STACK_C1_S3_EXO3_D0_5": pk_s3_stack_diag,
    }

    sr_map = {}
    cand_table = []
    for nm, pk in configs.items():
        sr = core.simulate_short_slot_overlay(env, pk, entry_mode="C_STRICT", preempt_policy="EXACT_TRIGGER", rt_bps=120)
        ev = core.eval_adapter_metrics(env, sr, nm)
        sr_map[nm] = (sr, ev)
        wis, woos, w5 = ev["windows"]["IS_21_24"], ev["windows"]["OOS_25_26"], ev["windows"]["FULL_5Y"]
        ex_sp = compute_ex_best_spell(sr["ad_trades"], masks["EXO3_NB_ANY"], cal, w5["ratio_vs_base"])
        cand_table.append({
            "config": nm, "n_is": wis["n_ad"], "n_oos": woos["n_ad"], "n_5y": w5["n_ad"],
            "wr_5y": w5["ad_wr_pct"], "mean_5y": w5["ad_mean_pct"], "hold": w5["ad_avg_hold"],
            "missed_v23": ev["n_missed_short"], "ld_locks": ev["n_limitdown_locks"],
            "r_is": wis["ratio_vs_base"], "r_oos": woos["ratio_vs_base"], "r_5y": w5["ratio_vs_base"],
            "marginal_oos_vs_c1": round(woos["ratio_vs_base"] / 1.3476, 4) if "REF_C1" not in nm else 1.0,
            "ex3_5y": w5["ratio_ex_top3"], "ex_best_spell_5y": ex_sp["ratio_ex_best_spell"],
            "mdd_5y": w5["mdd_pct"], "dmdd_pp": w5["delta_mdd_pp"], "calmar": w5["calmar"],
            "excess_csi300_pp": w5["excess_csi300_pp"],
        })

    # Path 1 missed-V23 trade attribution
    nav23 = np.cumprod(1.0 + env["dr_base"])
    r20_lag1 = np.full(env["T"], np.nan)
    r20_lag1[21:] = nav23[20:-1] / nav23[:-21] - 1.0
    p1_details = {}
    for pnm, pm in [
        ("P1_V23_ROLL20_LAG1_LE0", np.nan_to_num(r20_lag1 <= 0.0, nan=False)),
        ("P1_V23_ROLL20_LAG1_LE0_NB", np.nan_to_num(r20_lag1 <= 0.0, nan=False) & exo["any_ab60_prev"].to_numpy(bool)),
        ("P1_EXO3_NB_ANY", masks["EXO3_NB_ANY"]),
        ("P1_EXO2_NB_ANY", masks["EXO2_NB_ANY"]),
    ]:
        dr_p1 = np.zeros(env["T"], dtype=np.float64)
        in_long, n_sw = False, 0
        missed_list = []
        for t in range(env["T"]):
            if pm[t]:
                if not in_long:
                    in_long = True; n_sw += 1
                    dr_p1[t] = (1.0 + dr_v3_b[t]) * (1.0 - 0.006) - 1.0
                else:
                    dr_p1[t] = dr_v3_b[t]
                for tr in env["st_by_buy"].get(t, []):
                    missed_list.append({
                        "buy_date": tr["buy_date"], "exit_date": tr["exit_date"],
                        "strategy": tr["strategy"], "code": tr["code6"],
                        "ret_pct": round(tr["net_ret"] * 100.0, 2),
                    })
            else:
                if in_long:
                    in_long = False; n_sw += 1
                    dr_p1[t] = (1.0 + env["dr_base"][t]) * (1.0 - 0.006) - 1.0
                else:
                    dr_p1[t] = env["dr_base"][t]
        missed_mult = float(np.prod([1.0 + x["ret_pct"] / 100.0 for x in missed_list])) if missed_list else 1.0
        p1_details[pnm] = {
            "days": int(pm.sum()), "switches": n_sw,
            "r_is": round(float(np.prod(1 + dr_p1[is_m]) / np.prod(1 + env["dr_base"][is_m])), 4),
            "r_oos": round(float(np.prod(1 + dr_p1[oos_m]) / np.prod(1 + env["dr_base"][oos_m])), 4),
            "r_5y": round(float(np.prod(1 + dr_p1) / np.prod(1 + env["dr_base"])), 4),
            "n_missed_v23": len(missed_list),
            "missed_v23_compound_mult": round(missed_mult, 2),
            "top_missed_v23": sorted(missed_list, key=lambda x: -x["ret_pct"])[:5],
        }

    # Detailed 6-Gate verification on M5 (clean D0..D5 stacked) AND M7 (D0..D7 stacked) AND M2 (standalone D0..D5)
    # 1. Truncation 2024/12/31
    out_raw = subprocess.check_output([sys.executable, str(Path(__file__)), "--trunc-worker"], text=True)
    tr_data = json.loads(out_raw.strip().splitlines()[-1])
    T_tr = int(tr_data["T"])
    trunc_diffs = {}
    trunc_mismatches = 0
    for tkey, full_nm in [("REF_C1", "REF_C1_S3_D0_ALONE"), ("M2_D5", "M2_E1_EXO3_ANY_D0_5"),
                          ("M5_D5", "M5_STACK_C1_EXO3_ANY_D0_5"), ("M6_G1B_D5", "M6_STACK_C1_EXO3_G1B_D0_5"),
                          ("M7_D7", "M7_STACK_C1_EXO3_ANY_D0_7")]:
        sr_f = sr_map[full_nm][0]
        diff = float(np.max(np.abs(sr_f["daily_ret"][:T_tr] - np.array(tr_data["configs"][tkey]["daily_ret"]))))
        trunc_diffs[full_nm] = diff
        tdf = sr_f["ad_trades"]
        f_closed = [
            [str(r.entry_date), str(r.exit_date), str(r.code), round(float(r.ret), 6)]
            for r in tdf[(tdf["exit_date"] <= "2024-12-31") & (tdf["exit_reason"] != "HOLDING_OPEN_EOD")].itertuples(index=False)
        ] if not tdf.empty else []
        if f_closed != tr_data["configs"][tkey]["closed"]:
            trunc_mismatches += 1
    mask_diffs = {k: int(np.sum(masks[k][:T_tr] != np.array(tr_data["masks"][k], dtype=bool))) for k in ("EXO3_NB_ANY", "EXO3_NB_G1B", "EXO2_NB_ANY")}

    # 2. 2,000x Permutation on M5 (clean D0..D5) and M2 (standalone D0..D5)
    rng = np.random.default_rng(20261202)
    nf_dir = env["nf_dir"]
    nf_dates = np.load(nf_dir / "dates.npy").astype("<U10")
    nf_d2i = {str(d): i for i, d in enumerate(nf_dates)}

    def _run_perm(tdf: pd.DataFrame) -> dict:
        if tdf.empty:
            return {"n": 0, "p_same": 1.0, "p_spell": 1.0}
        pools = []
        for r in tdf.itertuples(index=False):
            et, xt = int(r.ent_t), int(r.ex_t)
            ts_nf = nf_d2i[cal[et - 1]]
            ht_t = np.asarray(np.load(nf_dir / "has_trade.npy", mmap_mode="r")[ts_nf], bool)
            tr_t = np.asarray(np.load(nf_dir / "tradable_T.npy", mmap_mode="r")[ts_nf], bool)
            st_t = np.asarray(np.load(nf_dir / "is_st.npy", mmap_mode="r")[ts_nf], bool)
            gv_t = np.asarray(np.load(nf_dir / "gov_block.npy", mmap_mode="r")[ts_nf], bool)
            dl_t = np.asarray(np.load(nf_dir / "days_listed.npy", mmap_mode="r")[ts_nf], np.float32)
            a20_t = np.asarray(np.load(nf_dir / "amt20_yi.npy", mmap_mode="r")[ts_nf], np.float32)
            ok_j = (
                env["non_bj"] & ht_t & tr_t & (~st_t) & (~gv_t) & (dl_t >= 60) & (a20_t >= 2.0)
                & env["ht"][et] & env["buy_d"][et] & env["ht"][xt] & env["sell_d"][xt]
                & np.isfinite(env["ao"][et]) & (env["ao"][et] > 0) & np.isfinite(env["ao"][xt]) & (env["ao"][xt] > 0)
            )
            js = np.flatnonzero(ok_j)
            pools.append((env["ao"][xt, js].astype(np.float64) * 0.99375) / (env["ao"][et, js].astype(np.float64) * 1.00575) - 1.0)
        obs_m = float(np.prod(1.0 + tdf["ret"].to_numpy(float)))
        rm = np.array([float(np.prod(1.0 + np.array([pv[int(rng.integers(0, len(pv)))] for pv in pools]))) for _ in range(2000)])
        return {"n_trades": len(tdf), "obs_mult_120": round(obs_m, 4), "rand_p50": round(float(np.median(rm)), 4),
                "p_val_same_dates": round(float((rm >= obs_m).mean()), 4)}

    perm_m5 = _run_perm(sr_map["M5_STACK_C1_EXO3_ANY_D0_5"][0]["ad_trades"])
    perm_m2 = _run_perm(sr_map["M2_E1_EXO3_ANY_D0_5"][0]["ad_trades"])
    perm_m7 = _run_perm(sr_map["M7_STACK_C1_EXO3_ANY_D0_7"][0]["ad_trades"])

    # 3. K-line raw a_daily check across ALL unique trades in M5 & M7
    all_tr_chk = pd.concat([sr_map["M5_STACK_C1_EXO3_ANY_D0_5"][0]["ad_trades"],
                            sr_map["M7_STACK_C1_EXO3_ANY_D0_7"][0]["ad_trades"]], ignore_index=True).drop_duplicates(["code", "entry_date", "exit_date"])
    tks_all, dts_all, c2tk = set(), set(), {}
    for r in all_tr_chk.itertuples(index=False):
        c6 = str(r.code).zfill(6)
        suf = ".SH" if c6.startswith("6") else ".SZ"
        tks_all.add(c6 + suf); c2tk[c6] = c6 + suf
        dts_all.add(str(r.entry_date)); dts_all.add(str(r.exit_date))
    lk = {}
    for fn in ("a_daily.parquet", "a_delisted_daily.parquet"):
        fp = PRICE_DIR / fn
        if not fp.exists():
            continue
        for batch in pq.ParquetFile(fp).iter_batches(batch_size=150_000, columns=["date", "ticker", "open", "close", "qfq_factor"]):
            bdf = batch.to_pandas()
            bdf["ds"] = bdf["date"].to_numpy("datetime64[D]").astype("<U10")
            m = bdf["ticker"].isin(tks_all) & bdf["ds"].isin(dts_all)
            if m.any():
                sub = bdf[m]
                for ds_v, tk_v, op_v, cl_v, qf_v in zip(sub["ds"], sub["ticker"], sub["open"], sub["close"], sub["qfq_factor"]):
                    lk[(str(tk_v), str(ds_v))] = (float(op_v) / float(qf_v), float(cl_v) / float(qf_v), float(qf_v))
    pa.default_memory_pool().release_unused()

    tr23_by_d = {}
    for r in tr23_df.itertuples(index=False):
        tr23_by_d.setdefault(str(r.buy_date), []).append((str(r.strategy), str(r.code6), float(r.buy_hhmm), round(float(r.net_ret) * 100.0, 2)))

    kl_samples = []
    max_kl_diff = 0.0
    for r in all_tr_chk.itertuples(index=False):
        tk = c2tk[str(r.code).zfill(6)]
        ki, kx = lk.get((tk, str(r.entry_date))), lk.get((tk, str(r.exit_date)))
        if ki and kx:
            ex_k = kx[1] if str(r.exit_reason) == "HOLDING_OPEN_EOD" else kx[0]
            rsim = float(r.exit_px) / float(r.entry_px)
            rk = ex_k / ki[0]
            dp = abs(rsim - rk) / max(abs(rk), 1e-9) * 100.0
            max_kl_diff = max(max_kl_diff, dp)
            kl_samples.append({
                "code": str(r.code), "name": str(r.name), "entry_date": str(r.entry_date), "exit_date": str(r.exit_date),
                "strat": str(r.strat), "slice_tag": str(r.slice_tag), "ret_pct": float(r.ret_pct),
                "sim_ratio": round(rsim, 6), "raw_ratio": round(rk, 6), "diff_pct": round(dp, 8),
                "preempt_v23_triggers": tr23_by_d.get(str(r.exit_date), []),
            })

    # Preemption timing split (09:25 vs 09:35+) on M5 trades
    m5_tr = sr_map["M5_STACK_C1_EXO3_ANY_D0_5"][0]["ad_trades"]
    m5_0925, m5_0935 = 0, 0
    for r in m5_tr.itertuples(index=False):
        hits = tr23_by_d.get(str(r.exit_date), [])
        if any(h[2] <= 930.0 for h in hits):
            m5_0925 += 1
        elif hits:
            m5_0935 += 1

    static_res = _static_audit()
    rss_final = core.peak_rss_mb()

    # Check git clean on production v3_long_term_strategy
    git_st = subprocess.check_output(["git", "-C", str(SIM.parent), "status", "--short", "sim-portfolio/backtests_astock/v3_long_term_strategy/"], text=True).strip()

    # Build final summary.json and postmortem_findings.json
    summary = {
        "verdict": "NO_GO_NEW_SLUMP_SWITCH_KEEP_C1_S3_D0_ALONE",
        "verdict_cn": "新设横盘萎靡切长线模块整体证伪（No-Go）：路径1暂停短线全期大亏（5Y仅0.44x至0.67x）；路径2纯外生萎靡子策略（V3.2或慢牛卡）在盲测OOS 2025至2026独立净增厚均为负（0.827x / 0笔，跑输既有基准C1 S3首日1.3476x），实盘仍建议只保留已过关的 C1_S3_D0_ALONE（1.3624x / 6笔）。",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_rss_mb": rss_final,
        "rss_under_1800mb": rss_final < 1800.0,
        "production_v3_git_clean": git_st == "",
        "timelines": {
            "v23_5y": {"start": cal[0], "end": cal[-1], "T": len(cal), "IS_days": int(is_m.sum()), "OOS_days": int(oos_m.sum()),
                       "nav_5y": 6451466704.87, "mdd_pct": -28.80, "calmar": 312.25},
            "v32_native_6y": {"start": v3_dates[0], "end": v3_dates[-1], "T": len(v3_dates), "IS_mult": 4.402, "OOS_mult": 5.753, "full6y_mult": 25.326},
            "v32_common_5y": {"start": cal[0], "end": cal[-1], "T": len(cal), "IS_mult": 7.330, "OOS_mult": 5.688, "full5y_mult": 41.690, "mdd_pct": -48.95},
        },
        "causal_t1_trap": {
            "sync_r20_le_0": {"days": 80, "spells": 20, "v23_mult": 0.9368, "v23_ret_pct": -6.32, "v32b_ret_pct": 43.58},
            "causal_t1_r20_le_0": {"days": 80, "spells": 20, "is_days": 69, "is_spells": 15, "oos_days": 11, "oos_spells": 5,
                                   "v23_mult": 2.8320, "v23_ret_pct": 183.20, "v23_is_pct": 113.47, "v23_oos_pct": 32.66, "v32b_ret_pct": 58.77},
        },
        "path1_pause_control": p1_details,
        "path2_candidates_120bps": cand_table,
        "preemption_hhmm_m5": {"total_trades": len(m5_tr), "preempted_by_0925_v23": m5_0925, "preempted_by_0935plus_v23": m5_0935},
        "gate_truncation_20241231": {
            "trunc_T": T_tr, "trunc_rss_mb": tr_data["rss_mb"],
            "daily_ret_max_abs_diff": trunc_diffs, "mask_diffs": mask_diffs, "trade_mismatches": trunc_mismatches,
            "passed": all(v < 1e-10 for v in trunc_diffs.values()) and all(v == 0 for v in mask_diffs.values()) and trunc_mismatches == 0,
        },
        "gate_permutation_2000": {"M2_standalone": perm_m2, "M5_D0_D5": perm_m5, "M7_D0_D7": perm_m7},
        "gate_kline_reconcile": {"checked": len(kl_samples), "max_diff_pct": round(max_kl_diff, 8), "passed": max_kl_diff < 1e-3, "samples": kl_samples},
        "gate_static_audit": static_res,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    postmortem = {
        "verdict": "NO_GO",
        "primary_finding": "Both Path 1 (Pause V23.0 -> V3.2) and Path 2 (Exogenous Slump V3.2 / Slow-Bull Empty-Slot Extensions) fail out-of-sample marginal validation under CICC QMT 120 bps slippage against keeping REF_C1_S3_D0_ALONE (1.3624x, OOS 1.3476x).",
        "physical_boundaries": [
            {
                "boundary": "1_CAUSAL_T1_REBOUND_EXPLOSION",
                "detail": "Synchronous roll20[t]<=0% (80d, V23=-6.32%) suffers fatal look-ahead bias by excluding violent rebound days; strict T-1 lag roll20[t-1]<=0% yields V23=+183.20% (2.832x). Pausing V23.0 under any regime destroys 5Y wealth (0.4407x to 0.6712x, missing 13-59 V23 trades including +38%..+146% monster rebounds).",
            },
            {
                "boundary": "2_HOLD_TO_EXIT_OPPORTUNITY_COST",
                "detail": "Even when entering only on C_STRICT empty days, refusing to preempt long-term positions when V23.0 triggers (HOLD_TO_EXIT) misses 10-29 V23.0 trades and collapses 5Y relative ratio to 0.0248x-0.1042x. Unconditional 09:30 preemption (0 missed V23.0) is strictly mandatory.",
            },
            {
                "boundary": "3_OOS_REGIME_SCARCITY_AND_S2_DRAG",
                "detail": "In IS (2022-2024), V23.0 had a true 28-day sideways slump in 2023 Q1 (V23 full-year 8.20x) where EXO3_NB_ANY overlapped 46 empty days and V3.2 D0..D5 won 88.9% (1.553x). In OOS (2025-2026), V23.0 compounded 268.5x (2025) and 82.6x (2026) with max empty spell only 7-8d; EXO3_NB_ANY only occurred on 7 empty days across 22 OOS months (mostly 1-2d dips, where V3.2 Mode B lost -31.08%), and all 3 marginal OOS trades (all S2 rotation: 301377 -12.03%, 300017 -4.00%, 000035 -2.03%) lost money (0.8273x standalone, dragging stacked OOS down from 1.3476x to 1.1149x).",
            },
            {
                "boundary": "4_SLOWBULL_CARD_120BPS_WALL",
                "detail": "Newly constructed institutional slow-bull scorecards (SLUMP_SB / SLUMP_SB_IGN) average ~2.5-3.5 days hold before V23.0 preempts, which is structurally too short for slow-moving trend stocks to clear 120 bps cross-line slippage (IS 0.84x-1.10x, ex3<1.00x; T106 triggered 0 OOS trades).",
            },
            {
                "boundary": "5_S3_ONLY_POSTHOC_OBSERVATION",
                "detail": "Diagnostic check removing S2 inside EXO3_NB_ANY (STACK + C1 + S3 D1..D5) yields IS 1.3766x / OOS 1.3476x / 5Y 1.8551x / ex3 1.2555x, but all +36% incremental gain came from 4 trades in 2023 Q1 with ZERO marginal validation trades in OOS (2025-2026), plus dropping S2 after seeing OOS is post-hoc.",
            },
        ],
        "recommended_live_action": "Keep existing REF_C1_S3_D0_ALONE (V3.2 S3 fresh D0 only, 1.3624x / OOS 1.3476x) unchanged. Do NOT deploy pause-switching or S2/slump extensions.",
        "verification": {
            "peak_rss_mb": rss_final,
            "truncation_20241231_passed": summary["gate_truncation_20241231"]["passed"],
            "kline_reconcile_passed": summary["gate_kline_reconcile"]["passed"],
            "static_audit_passed": static_res["passed"],
            "production_git_clean": git_st == "",
        },
    }
    (OUT_DIR / "postmortem_findings.json").write_text(json.dumps(postmortem, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== [Step4] Final 120 bps Candidate Table ===")
    print(pd.DataFrame(cand_table).to_string(index=False))
    print(f"\n[Step4] Peak RSS={rss_final} MB (<1800={rss_final<1800}) | Trunc={summary['gate_truncation_20241231']['passed']} | Kline={summary['gate_kline_reconcile']['passed']} | Static={static_res['passed']} | GitClean={git_st==''}")


if __name__ == "__main__":
    if "--trunc-worker" in sys.argv:
        _trunc_worker()
    else:
        main()
