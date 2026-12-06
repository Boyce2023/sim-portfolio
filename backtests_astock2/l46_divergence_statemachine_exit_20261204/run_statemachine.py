#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_statemachine.py — Rigorous 5Y (2021-2026) backtest & audit of Buwen's divergence wave state machine."""
from __future__ import annotations

import ast
import gc
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
FINAL_DIR = OUT_DIR.parent / "l46_final_synthesis_audit_20261204"
AUDIT_DIR = OUT_DIR.parent / "l46_youzi_crash_exit_and_pol_audit_20261204"
for _p in (str(OUT_DIR), str(FINAL_DIR), str(AUDIT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from l46_final_common import (  # noqa: E402
    A_DAILY_PQ, A_DELIST_PQ, B1_SPEC, IS_HI, IS_LO, VAL_HI, VAL_LO, VLT_HI, VLT_LO,
    build_final_context, build_l45_queue, calc_fee_rates, rss_mb, score_l41_scheme, slice_d15_metrics,
)
from l46_final_schemes import (  # noqa: E402
    FROZEN_FINAL_SPECS, apply_final_scheme, perturb_final_spec, sample_mc_world,
)
from audit_features import build_youzi_and_div_ctx  # noqa: E402
from part1_autopsy import build_shakeout_autopsy  # noqa: E402
from sm_common import (  # noqa: E402
    eval_daily_ew_sm, eval_paired_sm_exit_only, perturb_sm_cfg, run_sm_sim, sample_sm_mults,
)
from sm_specs import build_sm_specs  # noqa: E402

sys.dont_write_bytecode = True


def load_raw_px_map(trades_list: list[pd.DataFrame]) -> dict[tuple[str, str], tuple[float, float, float]]:
    req_tk: set[str] = set()
    req_dt: set[str] = set()
    for tr in trades_list:
        if not tr.empty:
            req_tk.update(tr["ticker"].astype(str).tolist())
            req_dt.update(tr["entry_date"].astype(str).tolist())
            req_dt.update(tr["exit_date"].astype(str).tolist())
    raw_map: dict[tuple[str, str], tuple[float, float, float]] = {}
    for pq_p in (A_DAILY_PQ, A_DELIST_PQ):
        if not pq_p.exists():
            continue
        df_r = pd.read_parquet(pq_p, columns=["date", "ticker", "open", "close", "adj_close", "volume"])
        df_r["ds"] = pd.to_datetime(df_r["date"]).dt.strftime("%Y-%m-%d")
        df_r = df_r[df_r["ticker"].isin(req_tk) & df_r["ds"].isin(req_dt)]
        for r in df_r.itertuples(index=False):
            cl = float(r.close)
            ac = float(r.adj_close) if (np.isfinite(r.adj_close) and r.adj_close > 0) else cl
            ao_raw = float(r.open) * (ac / cl) if cl > 0 else np.nan
            raw_map[(str(r.ds), str(r.ticker))] = (ao_raw, ac, float(r.volume))
    return raw_map


def verify_sm_raw_trades(
    tr: pd.DataFrame, raw_map: dict[tuple[str, str], tuple[float, float, float]], rt_bps: float = 30.0,
) -> dict[str, Any]:
    if tr.empty:
        return {"n_checked": 0, "max_px_diff": 0.0, "max_ret_diff": 0.0, "same_day_swaps": 0, "vol_violations": 0}
    c_buy, c_sell = calc_fee_rates(rt_bps)
    max_px_d, max_ret_d, vol_v, same_sw = 0.0, 0.0, 0, 0
    prev_ex = -999
    for r in tr.itertuples(index=False):
        if int(r.ent_t) <= prev_ex:
            same_sw += 1
        prev_ex = int(r.ex_t)
        is_close_ex = (int(r.exit_hhmm) == 1500)
        k_in = (str(r.entry_date), str(r.ticker))
        k_ex = (str(r.exit_date), str(r.ticker))
        if k_in in raw_map:
            ao_i, _, v_i = raw_map[k_in]
            max_px_d = max(max_px_d, abs(ao_i - float(r.entry_adj_px)))
            if v_i <= 0:
                vol_v += 1
        if k_ex in raw_map:
            ao_x, ac_x, v_x = raw_map[k_ex]
            px_x = ac_x if is_close_ex else ao_x
            max_px_d = max(max_px_d, abs(px_x - float(r.exit_adj_px)))
            if v_x <= 0:
                vol_v += 1
            if k_in in raw_map:
                ao_i = raw_map[k_in][0]
                raw_ret = (px_x * (1.0 - c_sell)) / (ao_i * (1.0 + c_buy)) - 1.0
                max_ret_d = max(max_ret_d, abs(raw_ret - float(r.ret)))
    return {
        "n_checked": int(len(tr)), "max_px_diff": round(max_px_d, 8),
        "max_ret_diff": round(max_ret_d, 8), "same_day_swaps": same_sw, "vol_violations": vol_v,
    }


def verify_truncation_20241231(
    ctx_full: dict[str, Any], yctx_full: dict[str, Any], specs: dict[str, dict[str, Any]], check_ids: list[str],
) -> dict[str, Any]:
    t_cut = "2024-12-31"
    ctx_tr = build_final_context(t_cut, "trunc")
    yctx_tr = build_youzi_and_div_ctx(ctx_tr, t_cut)
    sp_champ = FROZEN_FINAL_SPECS["T10_Lean4_Spread"]

    sc_f, tr_f, tk_f, br_f, hd_f = apply_final_scheme(ctx_full, sp_champ)
    qd_f = build_l45_queue(ctx_full["b"], sc_f, tr_f, tk_f, sp_champ, ctx_full["rmaps"], VLT_HI, hd_arr=hd_f, br_arr=br_f)
    sc_t, tr_t, tk_t, br_t, hd_t = apply_final_scheme(ctx_tr, sp_champ)
    qd_t = build_l45_queue(ctx_tr["b"], sc_t, tr_t, tk_t, sp_champ, ctx_tr["rmaps"], t_cut, hd_arr=hd_t, br_arr=br_t)

    reg_f = ctx_full["w2"]["reg_dual"]
    reg_t = ctx_tr["w2"]["reg_dual"]
    out: dict[str, Any] = {}
    for xid in check_ids:
        ecfg = specs[xid]["cfg"]
        rf = run_sm_sim(ctx_full["b"]["px"], qd_f, reg_f, yctx_full, IS_LO, VLT_HI, 30.0, 95.0, ecfg, True, -2.0, 4.5)["trades"]
        rt = run_sm_sim(ctx_tr["b"]["px"], qd_t, reg_t, yctx_tr, IS_LO, t_cut, 30.0, 95.0, ecfg, True, -2.0, 4.5)["trades"]
        rf = rf[(rf["exit_date"].astype(str) <= t_cut) & (rf["exit_reason"] != "HOLDING_OPEN_EOD")] if not rf.empty else rf
        rt = rt[rt["exit_reason"] != "HOLDING_OPEN_EOD"] if not rt.empty else rt
        same_n = len(rf) == len(rt)
        max_d = float(np.max(np.abs(rf["ret"].to_numpy(float) - rt["ret"].to_numpy(float)))) if (same_n and len(rt) > 0) else (0.0 if same_n else 999.0)
        same_tk = bool((rf["code"].to_numpy() == rt["code"].to_numpy()).all()) if same_n else False
        out[xid] = {"n_trunc": int(len(rt)), "n_full": int(len(rf)), "exact_match": bool(same_n and same_tk and max_d < 1e-9), "max_ret_diff": round(max_d, 10)}
    del ctx_tr, yctx_tr
    gc.collect()
    return out


def check_ast_guardrails() -> dict[str, Any]:
    py_files = sorted(OUT_DIR.glob("*.py"))
    yf_hits, future_col_hits, qoq_hits, sqlite_ro_ok = 0, 0, 0, True
    bad_yf = "yf" + "inance"
    pat_fwd = re.compile(r"\bfw" + r"d_[a-zA-Z0-9_]+\b")
    pat_qoq = re.compile(r"\bfund_cnt_" + r"qoq\b")
    for fp in py_files:
        src = fp.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(fp))
        for sub in ast.walk(tree):
            if isinstance(sub, ast.Import):
                yf_hits += sum(1 for a in sub.names if bad_yf in a.name)
            elif isinstance(sub, ast.ImportFrom):
                if sub.module and bad_yf in sub.module:
                    yf_hits += 1
        future_col_hits += len(pat_fwd.findall(src))
        qoq_hits += len(pat_qoq.findall(src))
        if "sqlite3.connect" in src and "?mode=ro" not in src:
            sqlite_ro_ok = False
    prod_dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "sim-portfolio/backtests_astock/v3_long_term_strategy", "sim-portfolio/portfolio_state.json"],
        text=True,
    ).strip()
    return {
        "files_scanned": len(py_files), "yfinance_imports": yf_hits, "future_col_hits": future_col_hits,
        "qoq_hits": qoq_hits, "sqlite_ro_ok": sqlite_ro_ok, "prod_untouched": (prod_dirty == ""),
    }


def main() -> None:
    t0 = time.time()
    ctx = build_final_context(VLT_HI, "full")
    yctx = build_youzi_and_div_ctx(ctx, VLT_HI)
    b, rmaps = ctx["b"], ctx["rmaps"]
    px = b["px"]
    reg_dual = ctx["w2"]["reg_dual"]

    sp_champ = FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    sc_ch, tier_ch, tk_ch, br_ch, hd_ch = apply_final_scheme(ctx, sp_champ)
    qd_ch = build_l45_queue(b, sc_ch, tier_ch, tk_ch, sp_champ, rmaps, VLT_HI, hd_arr=hd_ch, br_arr=br_ch)

    specs = build_sm_specs()
    r0 = run_sm_sim(px, qd_ch, reg_dual, yctx, IS_LO, VLT_HI, 30.0, 95.0, specs["E0_BASE"]["cfg"], True, -2.0, 4.5)
    m0 = slice_d15_metrics(r0, IS_LO, VLT_HI, True)
    assert abs(m0["mult"] - 531.3366) < 1e-3 and m0["n"] == 85, f"E0 parity failed: {m0}"
    base_trades = r0["trades"]

    # Part 1: Shakeout Autopsy
    autopsy_df = build_shakeout_autopsy(px, reg_dual, yctx, base_trades, qd_ch, specs)
    autopsy_df.to_csv(OUT_DIR / "shakeout_autopsy.csv", index=False)
    print(f"[Part 1] Saved shakeout_autopsy.csv ({len(autopsy_df)} rows >= 8pp loss)")

    # Part 2: Evaluate all state-machine variants
    ew_base = eval_daily_ew_sm(px, reg_dual, yctx, qd_ch, specs["E0_BASE"]["cfg"], 30.0)
    rows_m: list[dict[str, Any]] = []
    exit_reason_stats: dict[str, dict[str, int]] = {}
    raw_audit_ok: dict[str, dict[str, Any]] = {}
    r30_map: dict[str, dict[str, Any]] = {}

    print(f"\n=== [Part 2: {len(specs)} State-Machine Variants on Frozen L4.6 T10_Lean4_Spread] ===")
    for xid, xsp in specs.items():
        ecfg = xsp["cfg"]
        r30 = run_sm_sim(px, qd_ch, reg_dual, yctx, IS_LO, VLT_HI, 30.0, 95.0, ecfg, True, -2.0, 4.5)
        r30_map[xid] = r30
        r30_in = run_sm_sim(px, qd_ch, reg_dual, yctx, IS_LO, VLT_HI, 30.0, 95.0, ecfg, False, -2.0, 4.5)
        r120 = run_sm_sim(px, qd_ch, reg_dual, yctx, IS_LO, VLT_HI, 120.0, 95.0, ecfg, True, -2.0, 4.5)

        mf = slice_d15_metrics(r30, IS_LO, VLT_HI, True)
        mf_in = slice_d15_metrics(r30_in, IS_LO, VLT_HI, False)
        mi = slice_d15_metrics(r30, IS_LO, IS_HI, False)
        mv = slice_d15_metrics(r30, VAL_LO, VAL_HI, True)
        mvl = slice_d15_metrics(r30, VLT_LO, VLT_HI, True)
        m120_f = slice_d15_metrics(r120, IS_LO, VLT_HI, True)
        m120_v = slice_d15_metrics(r120, VLT_LO, VLT_HI, True)

        pd_stats, _ = eval_paired_sm_exit_only(px, reg_dual, yctx, base_trades, qd_ch, ecfg, 30.0)
        ew_m = ew_base if xid == "E0_BASE" else eval_daily_ew_sm(px, reg_dual, yctx, qd_ch, ecfg, 30.0)
        pf, pi, pv, pvl = pd_stats["full"], pd_stats["is"], pd_stats["val"], pd_stats["vault"]
        tr_df = r30["trades"]
        exit_reason_stats[xid] = tr_df["exit_reason"].value_counts().to_dict() if not tr_df.empty else {}
        avg_hold = round(float(tr_df["hold_days"].mean()), 2) if not tr_df.empty else 0.0
        n_close_ex = int((tr_df["exit_hhmm"] == 1500).sum()) if not tr_df.empty else 0

        row = {
            "variant_id": xid, "group": xsp["group"], "label": xsp["label"],
            "full_30_mult": mf["mult"], "full_incl924_mult": mf_in["mult"],
            "full_ex3": mf["ex3_mult"], "full_ex5": mf["ex5_mult"],
            "full_mdd_pct": mf["mdd_pct"], "full_calmar": mf["calmar"],
            "full_n": mf["n"], "avg_hold": avg_hold, "n_close_exits": n_close_ex,
            "full_wr_pct": mf["wr_pct"], "full_pnl_ratio": mf["pnl_ratio"],
            "full_c300_excess_pct": mf["csi300_excess_pct"],
            "is_30_mult": mi["mult"], "val_30_mult": mv["mult"],
            "vlt_30_mult": mvl["mult"], "vlt_ex3": mvl["ex3_mult"],
            "vlt_mdd_pct": mvl["mdd_pct"], "vlt_calmar": mvl["calmar"], "vlt_n": mvl["n"],
            "vlt_wr_pct": mvl["wr_pct"], "vlt_c300_excess_pct": mvl["csi300_excess_pct"],
            "full_120_mult": m120_f["mult"], "vlt_120_mult": m120_v["mult"],
            "ew_full_mean_pct": ew_m["full_mean_pct"], "ew_vlt_mean_pct": ew_m["vlt_mean_pct"],
            "ew_diff_full_pp": round(ew_m["full_mean_pct"] - ew_base["full_mean_pct"], 3),
            "ew_diff_vlt_pp": round(ew_m["vlt_mean_pct"] - ew_base["vlt_mean_pct"], 3),
            "pair_n_trig": pf["n_trig"], "pair_trig_wr_pct": pf["trig_wr_pct"],
            "pair_trig_mean_pp": pf["trig_mean_pp"], "pair_all_mean_pp": pf["all_mean_pp"],
            "pair_is_trig": pi["n_trig"], "pair_is_wr": pi["trig_wr_pct"], "pair_is_mean_pp": pi["trig_mean_pp"],
            "pair_val_trig": pv["n_trig"], "pair_val_wr": pv["trig_wr_pct"], "pair_val_mean_pp": pv["trig_mean_pp"],
            "pair_vlt_trig": pvl["n_trig"], "pair_vlt_wr": pvl["trig_wr_pct"], "pair_vlt_mean_pp": pvl["trig_mean_pp"],
        }
        rows_m.append(row)
        print(
            f"  {xid:30s} | FULL={mf['mult']:6.2f}x (120b={m120_f['mult']:6.2f}x,mdd={mf['mdd_pct']:5.1f}%,cal={mf['calmar']:4.2f})"
            f" | IS={mi['mult']:5.2f}x VAL={mv['mult']:4.2f}x VLT={mvl['mult']:4.2f}x | Pair={pf['n_trig']:2d}({pf['trig_wr_pct']:4.1f}%,{pf['trig_mean_pp']:+5.2f}pp) EWd={row['ew_diff_full_pp']:+5.2f}pp"
        )

    raw_map = load_raw_px_map([r["trades"] for r in r30_map.values()])
    for xid, r30 in r30_map.items():
        raw_chk = verify_sm_raw_trades(r30["trades"], raw_map, 30.0)
        assert raw_chk["same_day_swaps"] == 0 and raw_chk["vol_violations"] == 0 and raw_chk["max_ret_diff"] < 1e-6, f"{xid} raw audit failed: {raw_chk}"
        raw_audit_ok[xid] = raw_chk

    # MC50 Paired CRN Perturbation
    n_mc = 50
    print(f"\n=== [MC{n_mc}: Paired CRN (10% day drop + +-10% entry & state-machine thresholds)] ===")
    rng = np.random.default_rng(202612042)
    all_dates = np.unique(b["feat"]["ds"])
    mc_store: dict[str, dict[str, list[float]]] = {x: {"full": [], "vlt": [], "mdd": []} for x in specs}
    t_mc = time.time()
    for it in range(n_mc):
        world = sample_mc_world(rng, all_dates)
        sm_mults = sample_sm_mults(rng)
        scm_b, hdm_b, brm_b, rcm_b, trm_b = score_l41_scheme(b["feat"], b["extras"], B1_SPEC, world["mc_w"])
        thm = float(B1_SPEC["thr"]) + world["dt"]
        kd_mask = np.array([d in world["keep_d"] for d in b["feat"]["ds"]], dtype=bool)
        scm_bd = np.where(kd_mask, scm_b, -1e9)
        sp_m, _ = perturb_final_spec(sp_champ, world)
        scm, tier_m, tk_m, brm_m, hdm_m = apply_final_scheme(ctx, sp_m, scm_bd, brm_b, rcm_b, trm_b, hdm_b)
        qm = build_l45_queue(b, scm, tier_m, tk_m, sp_m, rmaps, VLT_HI, thr=thm, hd_arr=hdm_m, br_arr=brm_m, rc_arr=rcm_b)
        for xid, xsp in specs.items():
            ex_m = perturb_sm_cfg(xsp["cfg"], world, sm_mults)
            rm = run_sm_sim(px, qm, reg_dual, yctx, IS_LO, VLT_HI, 30.0, thm, ex_m, True, -2.0, 4.5 * world["g_sc"])
            mf_m, mv_m = slice_d15_metrics(rm, IS_LO, VLT_HI, True), slice_d15_metrics(rm, VLT_LO, VLT_HI, True)
            mc_store[xid]["full"].append(mf_m["mult"])
            mc_store[xid]["vlt"].append(mv_m["mult"])
            mc_store[xid]["mdd"].append(mf_m["mdd_pct"])
        if (it + 1) % 10 == 0:
            print(f"  MC{n_mc} progress: {it+1}/{n_mc} ({time.time()-t_mc:.1f}s)")

    b_af, b_av = np.array(mc_store["E0_BASE"]["full"]), np.array(mc_store["E0_BASE"]["vlt"])
    for row in rows_m:
        xid = row["variant_id"]
        af, av, am = np.array(mc_store[xid]["full"]), np.array(mc_store[xid]["vlt"]), np.array(mc_store[xid]["mdd"])
        row["mc50_full_med"] = round(float(np.median(af)), 2)
        row["mc50_vlt_med"] = round(float(np.median(av)), 2)
        row["mc50_worst_mdd"] = round(float(np.min(am)), 2)
        row["mc50_beat_l46_pct"] = round(float((af > b_af).mean() * 100.0), 1)
        row["mc50_vlt_beat_l46_pct"] = round(float((av > b_av).mean() * 100.0), 1)

    pd.DataFrame(rows_m).to_csv(OUT_DIR / "statemachine_variants.csv", index=False)

    # 2024-12-31 physical truncation parity across key variants
    trunc_ids = [
        "E0_BASE", "E0_NoTrail", "XD2_Naive_MktDiv", "XC1_Naive_3B_YinCrash",
        "SM1_RepairCheck_Close", "SM1_RepairCheck_T2Open", "SM2a_Skip1st_2ndOpen",
        "SM3_2ndDiv_FailRepair_Close", "SM3_2ndDiv_FailRepair_T2Open",
        "SM4a_ClimaxHarvest_BaseHold", "SM4b_ClimaxHarvest_Cap20d",
        "SM5a_FullWave_BaseHold", "SM5b_FullWave_Cap20d",
        "SM5c_RegimeAware_BaseHold", "SM5d_RegimeAware_BullCap20d",
        "SM6a_NoTrail_ClimaxOnly", "SM6b_NoTrail_2ndDivOnly",
    ]
    trunc = verify_truncation_20241231(ctx, yctx, specs, trunc_ids)
    all_trunc_ok = all(v["exact_match"] for v in trunc.values())
    max_trunc_diff = max(v["max_ret_diff"] for v in trunc.values())
    print(f"\n=== [2024-12-31 Truncation Proof] all_exact={all_trunc_ok} max_ret_diff={max_trunc_diff} ===")
    assert all_trunc_ok and max_trunc_diff == 0.0, f"Truncation failed: {trunc}"

    ast_chk = check_ast_guardrails()
    assert ast_chk["yfinance_imports"] == 0 and ast_chk["future_col_hits"] == 0 and ast_chk["qoq_hits"] == 0 and ast_chk["sqlite_ro_ok"] and ast_chk["prod_untouched"]

    summary = {
        "meta": {"cutoff_harness": VLT_HI, "runtime_sec": round(time.time() - t0, 1), "rss_mb": rss_mb()},
        "ast_guardrails": ast_chk,
        "truncation_20241231": {"all_exact": all_trunc_ok, "max_ret_diff": max_trunc_diff, "details": trunc},
        "raw_trade_audits_passed": len(raw_audit_ok),
        "shakeout_autopsy_summary": {
            "total_rows_ge_8pp": int(len(autopsy_df)),
            "xd2_count": int((autopsy_df["naive_rule"] == "XD2_Naive_MktDiv").sum()),
            "xc1_count": int((autopsy_df["naive_rule"] == "XC1_Naive_3B_YinCrash").sum()),
            "t1_repaired_count": int(autopsy_df["t1_repaired"].sum()),
            "did_climax_follow_count": int(autopsy_df["did_climax_follow"].sum()),
        },
        "variants": rows_m,
        "exit_reason_counts": exit_reason_stats,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[ALL DONE] in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
