#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_l47_missed_and_resid_audit.py — Part A (Missed Signals + 1v2 Slots) & Part B (LOO-PCA Residual Alpha)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
UPG_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l47_zsxq_theme_upgrade_20261207")
US_SPLIT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l47_us_chain_split_20261207")
CORR_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l47_concept_correlation_20261207")
for _p in (str(THIS_DIR), str(UPG_DIR), str(US_SPLIT_DIR), str(CORR_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import us_chain_split_lib as ulib  # noqa: E402
import l47_common as c2  # noqa: E402
import pol_t2_common as p2c  # noqa: E402
import step2_s2_zsxq as s2  # noqa: E402
import run_zsxq_theme_backtest as rzt  # noqa: E402
import dominant_concept_bt_lib as dlib  # noqa: E402
import dual_fusion_bt_lib as flib  # noqa: E402
import rolling_pit_bt_lib as rpit  # noqa: E402
import missed_and_slot_lib as msl  # noqa: E402
import resid_alpha_lib as ral  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True


def _build_all_contexts() -> dict[str, Any]:
    full_cut, trunc_cut = c2.VLT_HI, "2024-12-31"
    tm = pd.read_parquet(ulib.DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "sw1"])
    sw1_map = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw1"].astype(str)))

    raw_fc = c2.build_final_context(full_cut, "full")
    raw_fp = p2c.build_policy_ctx(raw_fc, full_cut)
    raw_fz = s2.attach_zsxq_to_l461(raw_fc, full_cut)
    w8_f = ulib.load_w8_aux_for_pool(raw_fc["b"]["df"], full_cut, "full")
    base_ctx, base_pctx, base_zf = ulib.rebuild_ctx_for_us_variant(raw_fc, raw_fp, raw_fz, w8_f, full_cut, ulib.V1_CHAINS, ulib.map_v1)
    del raw_fc, raw_fp, raw_fz

    caches_f = rzt.build_static_caches(base_ctx, full_cut)
    caches_f["fam"] = dlib.build_family_t2_mats(caches_f["tctx"], caches_f["sub_raw"], full_cut)
    caches_f["clean_existing"] = dlib.build_has_clean_existing_matrix(
        base_ctx["b"]["px"]["dates"], base_ctx["b"]["px"]["codes"], caches_f["tctx"]["sub_mask"], full_cut,
    )
    px_f = base_ctx["b"]["px"]
    plan_f5a = flib.compute_zsxq_plan_with_lead(px_f["dates"], px_f["codes"], full_cut, "top1_cross", 0.60, 0.0, caches_f["clean_existing"])
    bun_f5a = flib.precompute_zsxq_feature_bundle(base_ctx, caches_f, plan_f5a)
    f5a_ctx, f5a_pctx, f5a_zf = flib.build_dual_fusion_ctx(base_ctx, base_pctx, base_zf, w8_f, caches_f, bun_f5a, 1.0, "dom", False)

    raw_tc = c2.build_final_context(trunc_cut, "trunc")
    raw_tp = p2c.build_policy_ctx(raw_tc, trunc_cut)
    raw_tz = s2.attach_zsxq_to_l461(raw_tc, trunc_cut)
    w8_t = ulib.load_w8_aux_for_pool(raw_tc["b"]["df"], trunc_cut, "trunc")
    tr_ctx, tr_pctx, tr_zf = ulib.rebuild_ctx_for_us_variant(raw_tc, raw_tp, raw_tz, w8_t, trunc_cut, ulib.V1_CHAINS, ulib.map_v1)
    del raw_tc, raw_tp, raw_tz

    return {
        "full_cut": full_cut, "trunc_cut": trunc_cut, "sw1_map": sw1_map,
        "base": (base_ctx, base_pctx, base_zf),
        "f5a": (f5a_ctx, f5a_pctx, f5a_zf),
        "trunc": (tr_ctx, tr_pctx, tr_zf),
        "plan_f5a": plan_f5a,
    }


def _build_f5a_base_queue(ctx: dict[str, Any], pctx: dict[str, Any], zf: dict[str, Any], cutoff: str) -> dict[int, list[dict[str, Any]]]:
    sp = c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    pf_cfg = c2.build_pf_specs()["PF7b_PM0_CounterGate"]
    sc, tier, tk, br, hd = c2.apply_l47_scheme(ctx, pctx, sp, pf_cfg, abl=rpit.SLIM4)
    sc = s2.apply_zsxq_overlay(sc, br, zf, rpit.ZCFG)
    return p2c.build_l45_queue(ctx["b"], sc, tier, tk, sp, ctx["rmaps"], cutoff, hd_arr=hd, br_arr=br)


def _run_part_a(bundle: dict[str, Any]) -> dict[str, Any]:
    print("\n=== PART A: Missed-While-Holding Audit & 1-Slot vs 2-Slot Test ===")
    full_cut, trunc_cut, sw1_map = bundle["full_cut"], bundle["trunc_cut"], bundle["sw1_map"]
    f5a_ctx, f5a_pctx, f5a_zf = bundle["f5a"]
    tr_ctx, tr_pctx, tr_zf = bundle["trunc"]
    veto_fn = lambda top: (str(top["branch"]) == "ROT") and (sw1_map.get(str(top["code"]).zfill(6), "") in rpit.CONS_SW1)

    qd_f = _build_f5a_base_queue(f5a_ctx, f5a_pctx, f5a_zf, full_cut)
    qd_t = _build_f5a_base_queue(tr_ctx, tr_pctx, tr_zf, trunc_cut)

    # 1. Baseline parity verification (828.79x, 82 trades, 6.81x OOS)
    rf_ref = rpit.eval_variant_d15(f5a_ctx, f5a_pctx, f5a_zf, sw1_map, full_cut, is_trunc=False)
    assert rf_ref["metrics"]["5Y_30bps"] == 828.79, rf_ref["metrics"]
    assert rf_ref["metrics"]["n_trades"] == 82, rf_ref["metrics"]
    assert rf_ref["metrics"]["OOS_30bps"] == 6.81, rf_ref["metrics"]
    r30_120 = p2c.run_pol_t2_sim(f5a_ctx, qd_f, c2.IS_LO, full_cut, 120.0, 95.0, True, -2.0, 4.5, veto_fn, None)
    b30 = rf_ref["trades"]
    b120 = r30_120["trades"]
    assert len(b30) == 82 and len(b120) == 82

    # 2. Verify standalone simulator has 0 diffs on all 82 bought trades
    i1_f = int(np.searchsorted(f5a_ctx["b"]["px"]["dates"], full_cut, side="right")) - 1
    for r in b30.itertuples(index=False):
        cands = [x for x in qd_f[int(r.ent_t)] if str(x["code"]).zfill(6) == str(r.code).zfill(6)]
        assert cands, f"Missing bought cand {r.code} at {r.entry_date}"
        chk = msl.eval_standalone_signal_exact(f5a_ctx, cands[0], i1_f, 30.0)
        assert abs(chk["ret"] - float(r.ret)) < 1e-12 and chk["exit_date"] == str(r.exit_date)
    print("  [Parity] Standalone exit simulator 0 diffs across all 82 bought trades!")

    # 3. Collect all missed-while-holding signals
    missed_df = msl.collect_missed_signals(f5a_ctx, qd_f, c2.IS_LO, full_cut, veto_fn, b30)
    missed_df.to_csv(THIS_DIR / "missed_signals_all.csv", index=False)
    summ_df = msl.summarize_bought_vs_missed(b30, b120, missed_df)
    summ_df.to_csv(THIS_DIR / "missed_vs_bought_summary.csv", index=False)
    print(f"  [Missed] raw={len(missed_df)}, dedup5d={int(missed_df['dedup_5d'].sum())}, same_as_held={int(missed_df['same_as_held'].sum())}")
    print(summ_df[summ_df["group_type"].isin(["WINDOW", "HELD_BRANCH", "HELD_OUTCOME"])].to_string(index=False))

    # 4. 1-Slot vs 2-Slot tests
    slot_specs = [
        ("1SLOT_100", {"n_slots": 1, "no_same_stock": False, "no_same_skip_to_next": True, "same_day_max_entries": 1, "alloc_mode": "eq_cap"}),
        ("2SLOT_50_50_ALLOW_SAME", {"n_slots": 2, "no_same_stock": False, "no_same_skip_to_next": True, "same_day_max_entries": 1, "alloc_mode": "eq_cap"}),
        ("2SLOT_50_50_NO_SAME_SKIP", {"n_slots": 2, "no_same_stock": True, "no_same_skip_to_next": True, "same_day_max_entries": 1, "alloc_mode": "eq_cap"}),
        ("2SLOT_50_50_NO_SAME_WAIT", {"n_slots": 2, "no_same_stock": True, "no_same_skip_to_next": False, "same_day_max_entries": 1, "alloc_mode": "eq_cap"}),
        ("2SLOT_50_50_SAMEDAY2_NOSAME", {"n_slots": 2, "no_same_stock": True, "no_same_skip_to_next": True, "same_day_max_entries": 2, "alloc_mode": "eq_cap"}),
        ("2SLOT_50_50_IND_SUB_NOSAME", {"n_slots": 2, "no_same_stock": True, "no_same_skip_to_next": True, "same_day_max_entries": 1, "alloc_mode": "ind_sub"}),
    ]
    slot_rows = []
    for vid, kw in slot_specs:
        row = msl.eval_slot_variant(vid, f5a_ctx, qd_f, tr_ctx, qd_t, veto_fn, full_cut, trunc_cut, **kw)
        if vid == "1SLOT_100":
            assert row["5Y_30bps"] == 828.79 and row["n_trades"] == 82 and row["OOS_30bps"] == 6.81 and row["trunc_ok"], row
        slot_rows.append(row)
        print(
            f"  [Slot] {vid:28s} | 5Y={row['5Y_30bps']}x (0={row['5Y_0bps']}x 120={row['5Y_120bps']}x)"
            f" 4Y={row['4Y_30bps']}x 3Y={row['3Y_30bps']}x OOS={row['OOS_30bps']}x"
            f" | MDD={row['MDD_pct']}% Cal={row['Calmar']} WR={row['WR_pct']}% n={row['n_trades']}"
            f" util={row['avg_cap_util_pct']}% occ={row['avg_slot_occ_pct']}% trunc={row['trunc_ok']}"
        )
    pd.DataFrame(slot_rows).to_csv(THIS_DIR / "slot1_vs_slot2_results.csv", index=False)

    ded = missed_df[missed_df["dedup_5d"]].copy()
    cols_show = ["signal_date", "entry_date", "code", "name", "strat", "score", "ret_pct", "hold_days", "exit_reason", "block_reason", "held_code", "held_name", "held_branch", "held_final_ret_pct"]
    top10_w = ded.sort_values("ret_pct", ascending=False).head(10)[cols_show].to_dict("records")
    top5_l = ded.sort_values("ret_pct", ascending=True).head(5)[cols_show].to_dict("records")
    return {
        "n_missed_raw": int(len(missed_df)),
        "n_missed_dedup5d": int(len(ded)),
        "n_same_as_held_raw": int(missed_df["same_as_held"].sum()),
        "n_same_as_held_dedup5d": int(ded["same_as_held"].sum()),
        "missed_vs_bought": summ_df.to_dict("records"),
        "top10_missed_winners_dedup5d": top10_w,
        "top5_missed_losers_dedup5d": top5_l,
        "slot_comparison": slot_rows,
    }


def _run_suite_part_b(
    base_tag: str, ctx_f: dict[str, Any], pctx_f: dict[str, Any], zf_f: dict[str, Any],
    ctx_t: dict[str, Any], pctx_t: dict[str, Any], zf_t: dict[str, Any],
    row_sub_f: np.ndarray, row_sub_t: np.ndarray,
    resid_f: dict[str, np.ndarray], resid_t: dict[str, np.ndarray],
    sw1_map: dict[str, str], full_cut: str, trunc_cut: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sp = c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    pf_cfg = c2.build_pf_specs()["PF7b_PM0_CounterGate"]
    sc0_f, tr_f, _, br_f, hd_f = c2.apply_l47_scheme(ctx_f, pctx_f, sp, pf_cfg, abl=rpit.SLIM4)
    sc0_f = s2.apply_zsxq_overlay(sc0_f, br_f, zf_f, rpit.ZCFG)
    sc0_t, tr_t, _, br_t, hd_t = c2.apply_l47_scheme(ctx_t, pctx_t, sp, pf_cfg, abl=rpit.SLIM4)
    sc0_t = s2.apply_zsxq_overlay(sc0_t, br_t, zf_t, rpit.ZCFG)

    ti_f = ctx_f["b"]["df"]["sig_ti"].to_numpy(np.int32)
    ti_t = ctx_t["b"]["df"]["sig_ti"].to_numpy(np.int32)

    rows: list[dict[str, Any]] = []
    diffs: list[dict[str, Any]] = []
    base_tr = None

    for vid in ral.RESID_VARIANT_IDS:
        sc_f = ral.apply_resid_variant(vid, sc0_f, br_f, row_sub_f, ti_f, resid_f)
        sc_t = ral.apply_resid_variant(vid, sc0_t, br_t, row_sub_t, ti_t, resid_t)
        rf = rpit.eval_variant_d15(ctx_f, pctx_f, zf_f, sw1_map, full_cut, sc_f, br_f, hd_f, tr_f, None, False)
        rt = rpit.eval_variant_d15(ctx_t, pctx_t, zf_t, sw1_map, trunc_cut, sc_t, br_t, hd_t, tr_t, None, True)

        tf24 = rf["trades"][rf["trades"]["entry_date"] <= trunc_cut].reset_index(drop=True)
        tt24 = rt["trades"].reset_index(drop=True)
        trunc_ok = (len(tf24) == len(tt24)) and all(
            (a.code == b.code and a.entry_date == b.entry_date and (
                (str(a.exit_date) <= trunc_cut and a.exit_date == b.exit_date and abs(a.ret - b.ret) < 1e-12)
                or (str(a.exit_date) > trunc_cut and str(b.exit_reason) == "HOLDING_OPEN_EOD")
            ))
            for a, b in zip(tf24.itertuples(index=False), tt24.itertuples(index=False))
        )
        assert trunc_ok, f"TRUNCATION DRIFT on {base_tag}/{vid}!"

        if vid == "BASELINE":
            base_tr = rf["trades"]
            d_list = []
        else:
            d_list = rpit.diff_trades_full(f"{base_tag}__{vid}", base_tr, rf["trades"])
            for d in d_list:
                d["baseline"] = base_tag
            diffs.extend(d_list)

        m = rf["metrics"]
        rows.append({"baseline": base_tag, "id": vid, **m, "n_diff": len(d_list), "trunc_ok": bool(trunc_ok)})
        print(
            f"  [{base_tag:4s}] {vid:28s} | 5Y={m['5Y_30bps']}x (0={m['5Y_0bps']}x 120={m['5Y_120bps']}x)"
            f" 4Y={m['4Y_30bps']}x 3Y={m['3Y_30bps']}x OOS={m['OOS_30bps']}x (120={m['OOS_120bps']}x)"
            f" | MDD={m['MDD_pct']}% Cal={m['Calmar']} WR={m['WR_pct']}% n={m['n_trades']} | diff={len(d_list)} trunc={trunc_ok}"
        )
    return rows, diffs


def _run_part_b(bundle: dict[str, Any]) -> dict[str, Any]:
    print("\n=== PART B: Rolling Leave-One-Out PCA Residual Alpha Audit ===")
    full_cut, trunc_cut, sw1_map = bundle["full_cut"], bundle["trunc_cut"], bundle["sw1_map"]
    base_ctx, base_pctx, base_zf = bundle["base"]
    f5a_ctx, f5a_pctx, f5a_zf = bundle["f5a"]
    tr_ctx, tr_pctx, tr_zf = bundle["trunc"]

    ce = pd.read_parquet(CORR_DIR / "concept_daily_excess_ew.parquet")
    cal_f = base_ctx["b"]["px"]["dates"]
    cal_t = tr_ctx["b"]["px"]["dates"]
    T_f, T_t = len(cal_f), len(cal_t)
    assert ce["trade_date"].astype(str).iloc[:T_f].tolist() == list(cal_f)
    E_f = ce.iloc[:T_f, 1:].to_numpy(np.float64)
    E_t = ce.iloc[:T_t, 1:].to_numpy(np.float64)

    resid_f = ral.compute_causal_loo_pca_residuals(E_f, window=120, refit_step=20, n_pcs=6)
    resid_t = ral.compute_causal_loo_pca_residuals(E_t, window=120, refit_step=20, n_pcs=6)
    for k in ("resid_r20", "resid_r60", "resid_sh60", "resid_unexp"):
        assert np.allclose(resid_f[k][:T_t], resid_t[k], equal_nan=True), f"PCA PIT leak in {k}!"
    print("  [PIT Check] Exact 0-diff between full and 2024-12-31 truncated LOO-PCA features!")

    rsub_f5a = rpit.extract_row_primary_sub(f5a_ctx, full_cut, bundle["plan_f5a"])
    rsub_base = rpit.extract_row_primary_sub(base_ctx, full_cut, None)
    rsub_tr = rpit.extract_row_primary_sub(tr_ctx, trunc_cut, None)

    rows_f5a, diffs_f5a = _run_suite_part_b("F5A", f5a_ctx, f5a_pctx, f5a_zf, tr_ctx, tr_pctx, tr_zf, rsub_f5a, rsub_tr, resid_f, resid_t, sw1_map, full_cut, trunc_cut)
    assert rows_f5a[0]["5Y_30bps"] == 828.79 and rows_f5a[0]["OOS_30bps"] == 6.81

    rows_base, diffs_base = _run_suite_part_b("BASE", base_ctx, base_pctx, base_zf, tr_ctx, tr_pctx, tr_zf, rsub_base, rsub_tr, resid_f, resid_t, sw1_map, full_cut, trunc_cut)
    assert rows_base[0]["5Y_30bps"] == 868.52 and rows_base[0]["OOS_30bps"] == 7.14

    all_rows = rows_f5a + rows_base
    all_diffs = diffs_f5a + diffs_base
    pd.DataFrame(all_rows).to_csv(THIS_DIR / "resid_alpha_l47_results.csv", index=False)
    pd.DataFrame(all_diffs).to_csv(THIS_DIR / "resid_alpha_trade_diffs.csv", index=False)
    return {
        "pca_stats": {
            "window": 120, "refit_step": 20, "n_pcs": 6,
            "r60_ge_5pct_rate": round(float(np.nanmean(resid_f["resid_r60"][180:] >= 0.05)), 4),
            "r60_le_m5pct_rate": round(float(np.nanmean(resid_f["resid_r60"][180:] <= -0.05)), 4),
            "unexp_ge_50_and_r20_pos_rate": round(float(np.nanmean((resid_f["resid_unexp"][180:] >= 0.50) & (resid_f["resid_r20"][180:] > 0.0))), 4),
        },
        "results": all_rows,
        "trade_diffs": all_diffs,
    }


def main() -> None:
    t0 = time.time()
    bundle = _build_all_contexts()
    part_a = _run_part_a(bundle)
    part_b = _run_part_b(bundle)
    summary = {"part_a": part_a, "part_b": part_b, "elapsed_sec": round(time.time() - t0, 2)}
    (THIS_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nALL DONE in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
