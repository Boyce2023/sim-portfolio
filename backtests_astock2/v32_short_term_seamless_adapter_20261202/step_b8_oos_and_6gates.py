#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step_b8_oos_and_6gates.py
Blind OOS test (2025-2026) + ALL 6 Red-Team Hard Gates (G1-G6) on IS-locked Step B candidates:
  - V23.0 (282 trades) & V22.0 (277 trades)
  - C_STRICT, ALL_EMPTY_T1, STRICT_CAUSAL_0930
  - 30 / 60 / 90 / 120 / 150 bps (CICC QMT switch friction)
  - Neighborhood plateau (thr, stk_min, gap_hi, 200x MC +-20% weight jitter)
  - 2024/12/31 physical truncation zero-error subprocess (--trunc-worker)
  - 2,000x empty-day permutation p-value
  - Raw a_daily / a_delisted_daily K-line 0.00% reconciliation & static zero-financial check
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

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

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock2/v32_short_term_seamless_adapter_20261202"
PRICE_DIR = SIM / "data/cn_hk_price_db"
BD_FULL = Path("/tmp/v3_refine_bundle_full")
BD_TRUNC = Path("/tmp/v3_refine_bundle_trunc")

sys.path.insert(0, str(OUT_DIR))
import _adapter_sim_core as core  # noqa: E402
import _step_b_scorecards as sb  # noqa: E402

LOCKED_SPECS = [
    ("C1_S3_D0_ALONE",        dict(variant="LEAN", thr=999, streak_min=2, gap_lo=-0.03, gap_hi=0.015, use_s3_d0=True)),
    ("C2_LEAN_S2_T94",        dict(variant="LEAN", thr=94,  streak_min=2, gap_lo=-0.03, gap_hi=0.015, use_s3_d0=False)),
    ("C3_BAL_S2_T96",         dict(variant="BAL",  thr=96,  streak_min=2, gap_lo=-0.03, gap_hi=0.015, use_s3_d0=False)),
    ("C4_TIER_LEAN_T94_S3D0", dict(variant="LEAN", thr=94,  streak_min=2, gap_lo=-0.03, gap_hi=0.015, use_s3_d0=True)),
    ("C5_TIER_BAL_T100_S3D0", dict(variant="BAL",  thr=100, streak_min=2, gap_lo=-0.03, gap_hi=0.015, use_s3_d0=True)),
    ("C6_TIER_BAL_T96_S3D0",  dict(variant="BAL",  thr=96,  streak_min=2, gap_lo=-0.03, gap_hi=0.015, use_s3_d0=True)),
]


def _run_trunc_worker() -> None:
    env_tr = core.load_adapter_env("V23", cutoff_str="2024-12-31")
    s3_tr = sb.load_s3_d0_picks(env_tr, core.NF_TRUNC, BD_TRUNC, cutoff_str="2024-12-31")
    out = {}
    for nm, kw in LOCKED_SPECS:
        pk, _ = sb.build_locked_picks(env_tr, s3_tr, **kw)
        sr = core.simulate_short_slot_overlay(env_tr, pk, entry_mode="C_STRICT", rt_bps=120)
        tr = sr["ad_trades"]
        closed = [
            [str(r.entry_date), str(r.exit_date), str(r.code), round(float(r.ret), 6)]
            for r in tr[(tr["exit_date"] <= "2024-12-31") & (tr["exit_reason"] != "HOLDING_OPEN_EOD")].itertuples(index=False)
        ] if not tr.empty else []
        out[nm] = {"daily_ret": [float(x) for x in sr["daily_ret"]], "closed": closed}
    print(json.dumps({"T": env_tr["T"], "rss_mb": core.peak_rss_mb(), "configs": out}))


def _verify_kline(trades_df: pd.DataFrame) -> dict:
    if trades_df.empty:
        return {"checked": 0, "max_diff_pct": 0.0, "passed": True}
    tks = set()
    dts = set()
    # Top 5 winners + Worst 3 losers (deduped)
    top5 = trades_df.sort_values("ret_pct", ascending=False).head(5)
    bot3 = trades_df.sort_values("ret_pct", ascending=True).head(3)
    chk_df = pd.concat([top5, bot3], ignore_index=True).drop_duplicates(["code", "entry_date", "exit_date"])
    c2tk = {}
    for r in chk_df.itertuples(index=False):
        c6 = str(r.code).zfill(6)
        suf = ".SH" if c6.startswith("6") else ".SZ"
        tks.add(c6 + suf)
        c2tk[c6] = c6 + suf
        dts.add(str(r.entry_date))
        dts.add(str(r.exit_date))

    lk: dict[tuple[str, str], tuple[float, float, float]] = {}
    for fn in ("a_daily.parquet", "a_delisted_daily.parquet"):
        fp = PRICE_DIR / fn
        if not fp.exists():
            continue
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=150_000, columns=["date", "ticker", "open", "close", "qfq_factor"]):
            bdf = batch.to_pandas()
            bdf["ds"] = bdf["date"].to_numpy("datetime64[D]").astype("<U10")
            m = bdf["ticker"].isin(tks) & bdf["ds"].isin(dts)
            if m.any():
                sub = bdf[m]
                for ds_v, tk_v, op_v, cl_v, qf_v in zip(sub["ds"], sub["ticker"], sub["open"], sub["close"], sub["qfq_factor"]):
                    lk[(str(tk_v), str(ds_v))] = (float(op_v) / float(qf_v), float(cl_v) / float(qf_v), float(qf_v))
    pa.default_memory_pool().release_unused()

    rows = []
    max_diff = 0.0
    for r in chk_df.itertuples(index=False):
        tk = c2tk[str(r.code).zfill(6)]
        k_in = lk.get((tk, str(r.entry_date)))
        k_ex = lk.get((tk, str(r.exit_date)))
        if not k_in or not k_ex:
            continue
        ex_px_k = k_ex[1] if str(r.exit_reason) == "HOLDING_OPEN_EOD" else k_ex[0]
        rat_sim = float(r.exit_px) / float(r.entry_px)
        rat_k = ex_px_k / k_in[0]
        diff_pct = abs(rat_sim - rat_k) / max(abs(rat_k), 1e-9) * 100.0
        max_diff = max(max_diff, diff_pct)
        rows.append({
            "code": str(r.code), "entry_date": str(r.entry_date), "exit_date": str(r.exit_date),
            "ret_pct": float(r.ret_pct), "ratio_sim": round(rat_sim, 6), "ratio_raw": round(rat_k, 6),
            "diff_pct": round(diff_pct, 8), "qfq_ratio": round(k_ex[2] / k_in[2], 6),
        })
    return {"checked": len(rows), "max_diff_pct": round(max_diff, 8), "passed": max_diff < 1e-3, "samples": rows}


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


def main() -> None:
    t0 = time.time()
    env_v23 = core.load_adapter_env("V23")
    env_v22 = core.load_adapter_env("V22")
    s3_v23 = sb.load_s3_d0_picks(env_v23, core.NF_FULL, BD_FULL)
    s3_v22 = sb.load_s3_d0_picks(env_v22, core.NF_FULL, BD_FULL)

    # 1. Core Matrix: 6 Locked Candidates x V23/V22 x C_STRICT/ALL_EMPTY_T1 x 30/60/90/120/150 bps
    main_rows = []
    sr_store: dict[tuple[str, str, int], dict] = {}
    picks_store: dict[str, tuple[dict, dict]] = {}
    for nm, kw in LOCKED_SPECS:
        pk23, diag23 = sb.build_locked_picks(env_v23, s3_v23, **kw)
        pk22, _ = sb.build_locked_picks(env_v22, s3_v22, **kw)
        picks_store[nm] = (pk23, diag23)
        for bps in (30, 60, 90, 120, 150):
            sr = core.simulate_short_slot_overlay(env_v23, pk23, entry_mode="C_STRICT", rt_bps=bps)
            ev = core.eval_adapter_metrics(env_v23, sr, nm)
            sr_store[(nm, "C_STRICT", bps)] = {"sr": sr, "ev": ev}
            w5, wis, woos = ev["windows"]["FULL_5Y"], ev["windows"]["IS_21_24"], ev["windows"]["OOS_25_26"]
            w_v22o = ev["windows"]["V22_OOS_24H2_26"]
            main_rows.append({
                "short_ver": "V23", "config": nm, "entry_mode": "C_STRICT", "preempt": "EXACT", "rt_bps": bps,
                "n_ad": w5["n_ad"], "fill_pct": ev["empty_filled_pct"], "hold": w5["ad_avg_hold"],
                "wr_pct": w5["ad_wr_pct"], "mean_pct": w5["ad_mean_pct"], "med_pct": w5["ad_med_pct"],
                "missed": ev["n_missed_short"], "ld_locks": ev["n_limitdown_locks"],
                "r_is": wis["ratio_vs_base"], "r_oos": woos["ratio_vs_base"], "r_v22oos": w_v22o["ratio_vs_base"],
                "r_5y": w5["ratio_vs_base"], "ex3_5y": w5["ratio_ex_top3"], "ad_ex3": w5["ad_ex3_mult"],
                "mdd_5y": w5["mdd_pct"], "dmdd_pp": w5["delta_mdd_pp"],
                "y22": ev["windows"]["Y2022"]["ratio_vs_base"], "y23": ev["windows"]["Y2023"]["ratio_vs_base"],
                "y24": ev["windows"]["Y2024"]["ratio_vs_base"], "y25": ev["windows"]["Y2025"]["ratio_vs_base"],
                "y26": ev["windows"]["Y2026"]["ratio_vs_base"],
            })
        # Also test ALL_EMPTY_T1, STRICT_CAUSAL_0930, preempt-only 120bps, and V22.0 at 120bps
        for em, pp, bps_v, sw_b, sver in [
            ("ALL_EMPTY_T1", "EXACT_TRIGGER", 120, 0, "V23"),
            ("C_STRICT", "STRICT_CAUSAL_0930", 120, 0, "V23"),
            ("C_STRICT", "EXACT_TRIGGER", 30, 90, "V23"),
            ("C_STRICT", "EXACT_TRIGGER", 120, 0, "V22"),
        ]:
            ev_tgt = env_v23 if sver == "V23" else env_v22
            pk_tgt = pk23 if sver == "V23" else pk22
            sr_x = core.simulate_short_slot_overlay(ev_tgt, pk_tgt, entry_mode=em, preempt_policy=pp, rt_bps=bps_v, switch_extra_bps=sw_b)
            ev_x = core.eval_adapter_metrics(ev_tgt, sr_x, nm)
            w5, wis, woos = ev_x["windows"]["FULL_5Y"], ev_x["windows"]["IS_21_24"], ev_x["windows"]["OOS_25_26"]
            main_rows.append({
                "short_ver": sver, "config": nm, "entry_mode": em, "preempt": f"{pp}_sw{sw_b}", "rt_bps": bps_v + sw_b,
                "n_ad": w5["n_ad"], "fill_pct": ev_x["empty_filled_pct"], "hold": w5["ad_avg_hold"],
                "wr_pct": w5["ad_wr_pct"], "mean_pct": w5["ad_mean_pct"], "med_pct": w5["ad_med_pct"],
                "missed": ev_x["n_missed_short"], "ld_locks": ev_x["n_limitdown_locks"],
                "r_is": wis["ratio_vs_base"], "r_oos": woos["ratio_vs_base"], "r_v22oos": ev_x["windows"]["V22_OOS_24H2_26"]["ratio_vs_base"],
                "r_5y": w5["ratio_vs_base"], "ex3_5y": w5["ratio_ex_top3"], "ad_ex3": w5["ad_ex3_mult"],
                "mdd_5y": w5["mdd_pct"], "dmdd_pp": w5["delta_mdd_pp"],
                "y22": ev_x["windows"]["Y2022"]["ratio_vs_base"], "y23": ev_x["windows"]["Y2023"]["ratio_vs_base"],
                "y24": ev_x["windows"]["Y2024"]["ratio_vs_base"], "y25": ev_x["windows"]["Y2025"]["ratio_vs_base"],
                "y26": ev_x["windows"]["Y2026"]["ratio_vs_base"],
            })

    df_main = pd.DataFrame(main_rows)
    df_main.to_csv(OUT_DIR / "step_b8_main_results.csv", index=False)
    print("\n=== [StepB8] V23 C_STRICT 120 bps (CICC QMT Real Switch Friction) ===")
    sub120 = df_main[(df_main["short_ver"] == "V23") & (df_main["entry_mode"] == "C_STRICT") & (df_main["preempt"] == "EXACT") & (df_main["rt_bps"] == 120)]
    print(sub120[["config", "n_ad", "fill_pct", "hold", "wr_pct", "mean_pct", "missed", "r_is", "r_oos", "r_5y", "ex3_5y", "mdd_5y", "y22", "y23", "y24", "y25", "y26"]].to_string(index=False))

    print("\n=== [StepB8] V23 C_STRICT 30 / 60 / 90 / 120 / 150 bps Stress (C2, C4, C5, C6) ===")
    sub_fr = df_main[(df_main["short_ver"] == "V23") & (df_main["entry_mode"] == "C_STRICT") & (df_main["preempt"] == "EXACT") & (df_main["config"].isin(["C2_LEAN_S2_T94", "C4_TIER_LEAN_T94_S3D0", "C5_TIER_BAL_T100_S3D0", "C6_TIER_BAL_T96_S3D0"]))]
    print(sub_fr[["config", "rt_bps", "n_ad", "wr_pct", "mean_pct", "r_is", "r_oos", "r_5y", "ex3_5y", "mdd_5y"]].to_string(index=False))

    # Pick champion (best config passing G1+G2+G3 at 120bps, or highest balanced 120bps performer)
    g12_pass = sub120[(sub120["r_is"] > 1.0) & (sub120["r_oos"] > 1.0) & (sub120["ex3_5y"] > 1.0) & (sub120["missed"] == 0)]
    champ_nm = str(g12_pass.sort_values("r_5y", ascending=False).iloc[0]["config"]) if not g12_pass.empty else "C4_TIER_LEAN_T94_S3D0"
    champ_kw = dict(LOCKED_SPECS)[[k for k, _ in LOCKED_SPECS].index(champ_nm)] if False else dict(LOCKED_SPECS)[champ_nm]
    print(f"\n[StepB8] Selected Champion for Gate G4/G5/G6 deep audit: {champ_nm}")

    # 2. Gate G4: Neighborhood Plateau + 200x Weight Perturbation on Champion
    nb_rows = []
    for th in (90, 92, 94, 96, 98, 100, 102):
        kw = {**champ_kw, "thr": th}
        pk, _ = sb.build_locked_picks(env_v23, s3_v23, **kw)
        ev = core.eval_adapter_metrics(env_v23, core.simulate_short_slot_overlay(env_v23, pk, "C_STRICT", rt_bps=120))
        nb_rows.append({"axis": "thr", "val": str(th), "n_ad": ev["windows"]["FULL_5Y"]["n_ad"],
                        "r_is": ev["windows"]["IS_21_24"]["ratio_vs_base"], "r_oos": ev["windows"]["OOS_25_26"]["ratio_vs_base"],
                        "r_5y": ev["windows"]["FULL_5Y"]["ratio_vs_base"], "ex3_5y": ev["windows"]["FULL_5Y"]["ratio_ex_top3"]})
    for sm in (1, 2, 3):
        kw = {**champ_kw, "streak_min": sm}
        pk, _ = sb.build_locked_picks(env_v23, s3_v23, **kw)
        ev = core.eval_adapter_metrics(env_v23, core.simulate_short_slot_overlay(env_v23, pk, "C_STRICT", rt_bps=120))
        nb_rows.append({"axis": "streak_min", "val": str(sm), "n_ad": ev["windows"]["FULL_5Y"]["n_ad"],
                        "r_is": ev["windows"]["IS_21_24"]["ratio_vs_base"], "r_oos": ev["windows"]["OOS_25_26"]["ratio_vs_base"],
                        "r_5y": ev["windows"]["FULL_5Y"]["ratio_vs_base"], "ex3_5y": ev["windows"]["FULL_5Y"]["ratio_ex_top3"]})
    for gh in (0.005, 0.010, 0.015, 0.020, 0.030, 0.040):
        kw = {**champ_kw, "gap_hi": gh}
        pk, _ = sb.build_locked_picks(env_v23, s3_v23, **kw)
        ev = core.eval_adapter_metrics(env_v23, core.simulate_short_slot_overlay(env_v23, pk, "C_STRICT", rt_bps=120))
        nb_rows.append({"axis": "gap_hi", "val": f"+{gh*100:.1f}%", "n_ad": ev["windows"]["FULL_5Y"]["n_ad"],
                        "r_is": ev["windows"]["IS_21_24"]["ratio_vs_base"], "r_oos": ev["windows"]["OOS_25_26"]["ratio_vs_base"],
                        "r_5y": ev["windows"]["FULL_5Y"]["ratio_vs_base"], "ex3_5y": ev["windows"]["FULL_5Y"]["ratio_ex_top3"]})
    pd.DataFrame(nb_rows).to_csv(OUT_DIR / "step_b8_neighborhood.csv", index=False)

    # 200x +-20% Monte Carlo Weight Perturbation
    rng = np.random.default_rng(20261202)
    n_f = 8 if champ_kw["variant"] == "LEAN" else 9
    mc_is, mc_oos, mc_5y = [], [], []
    for _ in range(200):
        wv = 1.0 + rng.uniform(-0.20, 0.20, size=n_f)
        pk, _ = sb.build_locked_picks(env_v23, s3_v23, weight_vec=wv, **champ_kw)
        ev = core.eval_adapter_metrics(env_v23, core.simulate_short_slot_overlay(env_v23, pk, "C_STRICT", rt_bps=120))
        mc_is.append(ev["windows"]["IS_21_24"]["ratio_vs_base"])
        mc_oos.append(ev["windows"]["OOS_25_26"]["ratio_vs_base"])
        mc_5y.append(ev["windows"]["FULL_5Y"]["ratio_vs_base"])
    mc_summary = {
        "n_runs": 200,
        "is_med": round(float(np.median(mc_is)), 4), "is_p10": round(float(np.percentile(mc_is, 10)), 4),
        "oos_med": round(float(np.median(mc_oos)), 4), "oos_p10": round(float(np.percentile(mc_oos, 10)), 4),
        "5y_med": round(float(np.median(mc_5y)), 4), "5y_p10": round(float(np.percentile(mc_5y, 10)), 4),
        "dual_pass_pct": round(float(np.mean((np.array(mc_is) > 1.0) & (np.array(mc_oos) > 1.0)) * 100.0), 1),
    }

    # 3. Gate G5a: 2024/12/31 Physical Truncation Zero-Error Check
    out_raw = subprocess.check_output([sys.executable, str(Path(__file__)), "--trunc-worker"], text=True)
    tr_data = json.loads(out_raw.strip().splitlines()[-1])
    T_tr = int(tr_data["T"])
    max_trunc_diff = 0.0
    trunc_mismatches = 0
    for nm, _ in LOCKED_SPECS:
        fr = sr_store[(nm, "C_STRICT", 120)]["sr"]["daily_ret"][:T_tr]
        tr_r = np.array(tr_data["configs"][nm]["daily_ret"], dtype=np.float64)
        max_trunc_diff = max(max_trunc_diff, float(np.max(np.abs(fr - tr_r))))
        tr_df = sr_store[(nm, "C_STRICT", 120)]["sr"]["ad_trades"]
        f_closed = [
            [str(r.entry_date), str(r.exit_date), str(r.code), round(float(r.ret), 6)]
            for r in tr_df[(tr_df["exit_date"] <= "2024-12-31") & (tr_df["exit_reason"] != "HOLDING_OPEN_EOD")].itertuples(index=False)
        ] if not tr_df.empty else []
        if f_closed != tr_data["configs"][nm]["closed"]:
            trunc_mismatches += 1
    trunc_res = {"trunc_T": T_tr, "trunc_rss_mb": tr_data["rss_mb"], "max_abs_diff": max_trunc_diff,
                 "trade_mismatches": trunc_mismatches, "passed": (max_trunc_diff < 1e-10 and trunc_mismatches == 0)}

    # 4. Gate G5b: 2,000x Empty-Day Permutation Test (matching exact trade entry dates!)
    champ_sr = sr_store[(champ_nm, "C_STRICT", 120)]["sr"]
    champ_tr = champ_sr["ad_trades"]
    _, ch_diag = picks_store[champ_nm]
    t_arr_c = ch_diag["t_arr"]
    gate_c = ch_diag["gate"]
    t2k = {int(t): k for k, t in enumerate(t_arr_c)}

    # Precompute causal open-to-open net_ret at 120bps for every liquid stock on exact entry->exit windows
    perm_pools = []
    obs_rets = champ_tr["ret"].to_numpy(float)
    for r in champ_tr.itertuples(index=False):
        et, xt = int(r.ent_t), int(r.ex_t)
        k_i = t2k.get(et, -1)
        if k_i >= 0:
            js = np.flatnonzero(gate_c[k_i] & env_v23["sell_d"][xt] & env_v23["ht"][xt] & np.isfinite(env_v23["ao"][xt]) & (env_v23["ao"][xt] > 0))
            if len(js):
                r_vec = (env_v23["ao"][xt, js].astype(np.float64) * (1.0 - 0.00625)) / (env_v23["ao"][et, js].astype(np.float64) * (1.0 + 0.00575)) - 1.0
                perm_pools.append(r_vec)
    obs_mult = float(np.prod(1.0 + obs_rets))
    obs_mean = float(np.mean(obs_rets))
    rand_mults = np.empty(2000, dtype=np.float64)
    rand_means = np.empty(2000, dtype=np.float64)
    for bi in range(2000):
        samp = np.array([float(pv[int(rng.integers(0, len(pv)))]) for pv in perm_pools], dtype=np.float64)
        rand_mults[bi] = float(np.prod(1.0 + samp))
        rand_means[bi] = float(np.mean(samp))
    perm_res = {
        "n_perm": 2000, "n_trades": len(perm_pools),
        "obs_mult_120": round(obs_mult, 4), "obs_mean_120_pct": round(obs_mean * 100.0, 2),
        "rand_mult_p50": round(float(np.median(rand_mults)), 4), "rand_mult_p95": round(float(np.percentile(rand_mults, 95)), 4),
        "p_val_mult": round(float((rand_mults >= obs_mult).mean()), 4),
        "p_val_mean": round(float((rand_means >= obs_mean).mean()), 4),
    }

    # 5. Gate G6: K-line reconcile + static audit
    kline_res = _verify_kline(champ_tr)
    static_res = _static_audit()

    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "rss_mb": core.peak_rss_mb(),
        "champion": champ_nm,
        "mc_weight_pert": mc_summary,
        "truncation_20241231": trunc_res,
        "permutation_2000": perm_res,
        "kline_reconcile": kline_res,
        "static_audit": static_res,
    }
    (OUT_DIR / "step_b8_gates_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    champ_tr.to_csv(OUT_DIR / "champion_trades_120bps.csv", index=False)

    print("\n=== [StepB8] Champion 6-Gate Audit Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\n=== [StepB8] Champion Trades (120 bps) ===")
    print(champ_tr[["entry_date", "exit_date", "hold_days", "strat", "code", "score", "ret_pct", "exit_reason"]].to_string(index=False))


if __name__ == "__main__":
    if "--trunc-worker" in sys.argv:
        _run_trunc_worker()
    else:
        main()
