#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_strict_pit_fund_audit.py — Exact L4.7 audit of fund_cnt_strict_pit & top50_pm_curr_yr_cnt."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = Path(__file__).resolve().parent
FUND_DIR = ROOT / "sim-portfolio/backtests_astock2/fund_all_signals_l47_20261209"
SEESAW_DIR = ROOT / "sim-portfolio/backtests_astock2/seesaw_b_end_joint_20261209"
for _p in (str(OUT_DIR), str(FUND_DIR), str(SEESAW_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import attention_pit_lib as apl  # noqa: E402
import run_block1_l47_joint as rb1  # noqa: E402
import block1_eval_lib as b1e  # noqa: E402
import l47_common as c2  # noqa: E402
import pol_t2_common as p2c  # noqa: E402
import step2_s2_zsxq as s2  # noqa: E402
import rolling_pit_bt_lib as rpit  # noqa: E402
import us_chain_split_lib as ulib  # noqa: E402
from l43_common import B1_SPEC, compute_daily_max_nonclx_sc, compute_row_sw2_flags, score_l41_scheme  # noqa: E402
from l45_common import extract_row_greeks_aligned  # noqa: E402
from l46_w1_common import build_row_maps  # noqa: E402
from l46_w1_features import RE_BIO  # noqa: E402
from w10_common import pwl  # noqa: E402
from w10_common_scorers import prepare_w10_features  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def build_strict_fc_ctx(ctx: dict[str, Any], strict_fc: np.ndarray, cutoff: str, mode: str) -> dict[str, Any]:
    """Rebuild ctx replacing old fund_cnt with fund_cnt_strict_pit (`all`, `pol_only`, or `pol_keep_safe`)."""
    b0 = ctx["b"]
    px = b0["px"]
    df = b0["df"].copy()
    old_fc = pd.to_numeric(df["fund_cnt"], errors="coerce").fillna(0.0).to_numpy(np.float32)

    if mode == "all":
        df["fund_cnt"] = strict_fc
        feat = prepare_w10_features(df, px)
    elif mode in ("pol_only", "pol_keep_safe"):
        # Compute feat under strict_fc ONLY to extract sc_pol cleanly, then merge into base feat
        df_s = df.copy()
        df_s["fund_cnt"] = strict_fc
        feat_s = prepare_w10_features(df_s, px)
        feat = {**b0["feat"], "comp8": dict(b0["feat"]["comp8"])}
        if mode == "pol_keep_safe":
            # Keep original safe mask, only replace pol_elig fc>=8 and pwl(fc) inside sc_pol
            old_sc_pol = feat["comp8"]["sc_pol"].copy()
            old_t = pwl(old_fc, [8.0, 30.0, 90.0], [5.0, 11.0, 17.0])
            new_t = pwl(strict_fc, [8.0, 30.0, 90.0], [5.0, 11.0, 17.0])
            sc_pol_new = np.where((old_sc_pol > -1e8) & (strict_fc >= 8.0), old_sc_pol + (new_t - old_t), -1e9).astype(np.float32)
            feat["comp8"]["sc_pol"] = sc_pol_new
        else:
            feat["comp8"]["sc_pol"] = feat_s["comp8"]["sc_pol"]
    else:
        raise ValueError(mode)

    sc0, hd0, br0, rc0, tr0 = score_l41_scheme(feat, b0["extras"], B1_SPEC)
    flags43 = compute_row_sw2_flags(df, b0["ctx43"])
    max_sc = compute_daily_max_nonclx_sc(df, sc0, flags43["is_climax"], b0["ctx43"]["T"], B1_SPEC["thr"])
    greeks = extract_row_greeks_aligned(px, df, sc0 >= 95.0)
    b_new = {
        **b0, "df": df, "feat": feat, "sc0": sc0, "hd0": hd0, "br0": br0,
        "rc0": rc0, "tr0": tr0, "max_sc": max_sc, "greeks": greeks,
    }
    w2_new = dict(ctx["w2"])
    w4a_new = dict(ctx["w4a"])
    if mode == "all":
        w2_new["fc"] = strict_fc
        is_bio = df["name"].astype(str).str.contains(RE_BIO, regex=True).to_numpy()
        b2_bio_new = np.where(is_bio & (strict_fc < 15.0), 1.0, 0.0).astype(np.float32)
        w4a_new["b2_bad"] = (w2_new["w1"]["b2_trad"] > 0.5) | (b2_bio_new > 0.5)
    rmaps = build_row_maps(b_new, sc0 >= 75.0)
    return {"b": b_new, "w2": w2_new, "w4a": w4a_new, "w45": ctx["w45"], "rmaps": rmaps}


def eval_ctx_full(ctx: dict[str, Any], pctx: dict[str, Any], zf: dict[str, Any], sw1_map: dict[str, str], cutoff: str, sc_ovr=None, br_ovr=None, tr_ovr=None, hd_ovr=None):
    sp = c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    pf_cfg = c2.build_pf_specs()["PF7b_PM0_CounterGate"]
    sc, tr, tk, br, hd = c2.apply_l47_scheme(ctx, pctx, sp, pf_cfg, abl=rpit.SLIM4)
    sc = s2.apply_zsxq_overlay(sc, br, zf, rpit.ZCFG)
    if sc_ovr is not None:
        sc = sc_ovr
    if tr_ovr is not None:
        tr = tr_ovr
    if br_ovr is not None:
        br = br_ovr
    if hd_ovr is not None:
        hd = hd_ovr
    qd = p2c.build_l45_queue(ctx["b"], sc, tr, tk, sp, ctx["rmaps"], cutoff, hd_arr=hd, br_arr=br)
    vf = lambda top: (str(top["branch"]) == "ROT") and (sw1_map.get(str(top["code"]).zfill(6), "") in rpit.CONS_SW1)
    r30 = rpit.run_l47_sim_h4(ctx, qd, c2.IS_LO, cutoff, 30.0, 95.0, vf, None)
    r120 = rpit.run_l47_sim_h4(ctx, qd, c2.IS_LO, cutoff, 120.0, 95.0, vf, None)
    r26 = rpit.run_l47_sim_h4(ctx, qd, "2026-01-01", cutoff, 30.0, 95.0, vf, None)
    rew30 = b1e.eval_daily_ew_top1(ctx, qd, c2.IS_LO, cutoff, 30.0, 95.0, vf)
    rew120 = b1e.eval_daily_ew_top1(ctx, qd, c2.IS_LO, cutoff, 120.0, 95.0, vf)
    m26s = p2c.slice_d15_metrics(r26, "2026-01-01", cutoff, True)
    row = {
        **b1e.extract_period_row(r30, r120, c2.IS_LO, "2025-12-31", "DEV5Y"),
        **b1e.extract_period_row(r30, r120, "2026-01-01", cutoff, "OOS26"),
        "OOS26_solo_30x": round(m26s["mult"], 2), "OOS26_solo_n": int(m26s["n"]),
        **b1e.extract_period_row(r30, r120, c2.VLT_LO, cutoff, "VLT"),
        **b1e.extract_period_row(r30, r120, c2.IS_LO, cutoff, "FULL"),
        **b1e.extract_period_row(rew30, rew120, c2.IS_LO, "2025-12-31", "EW_DEV5Y"),
        **b1e.extract_period_row(rew30, rew120, "2026-01-01", cutoff, "EW_OOS26"),
        **b1e.extract_period_row(rew30, rew120, c2.VLT_LO, cutoff, "EW_VLT"),
        **b1e.extract_period_row(rew30, rew120, c2.IS_LO, cutoff, "EW_FULL"),
    }
    return row, r30["trades"], rew30["top1_map"], (sc, tr, br, hd)


def check_trunc(ctx_t: dict[str, Any], pctx_t: dict[str, Any], zf_t: dict[str, Any], sw1_map: dict[str, str], tr_full: pd.DataFrame, trunc_cut: str, sc_t=None, br_t=None, tr_t=None, hd_t=None) -> bool:
    sp = c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    pf_cfg = c2.build_pf_specs()["PF7b_PM0_CounterGate"]
    sc, tr, tk, br, hd = c2.apply_l47_scheme(ctx_t, pctx_t, sp, pf_cfg, abl=rpit.SLIM4)
    sc = s2.apply_zsxq_overlay(sc, br, zf_t, rpit.ZCFG)
    if sc_t is not None:
        sc = sc_t
    if tr_t is not None:
        tr = tr_t
    if br_t is not None:
        br = br_t
    if hd_t is not None:
        hd = hd_t
    qd_t = p2c.build_l45_queue(ctx_t["b"], sc, tr, tk, sp, ctx_t["rmaps"], trunc_cut, hd_arr=hd, br_arr=br)
    vf = lambda top: (str(top["branch"]) == "ROT") and (sw1_map.get(str(top["code"]).zfill(6), "") in rpit.CONS_SW1)
    rt = rpit.run_l47_sim_h4(ctx_t, qd_t, c2.IS_LO, trunc_cut, 30.0, 95.0, vf, None)["trades"].reset_index(drop=True)
    tf24 = tr_full[tr_full["entry_date"] <= trunc_cut].reset_index(drop=True)
    return (len(tf24) == len(rt)) and all(
        a.code == b.code and a.entry_date == b.entry_date and (
            (str(a.exit_date) <= trunc_cut and a.exit_date == b.exit_date and abs(a.ret - b.ret) < 1e-12)
            or (str(a.exit_date) > trunc_cut and str(b.exit_reason) == "HOLDING_OPEN_EOD")
        ) for a, b in zip(tf24.itertuples(index=False), rt.itertuples(index=False))
    )


def main() -> None:
    t0 = time.time()
    full_cut, trunc_cut = c2.VLT_HI, "2024-12-31"
    tm = pd.read_parquet(ulib.DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "sw1"])
    sw1_map = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw1"].astype(str)))

    _, (f5a_ctx, f5a_pctx, f5a_zf) = rb1.build_f5a_pair(full_cut, "full")
    _, (tr_ctx, tr_pctx, tr_zf) = rb1.build_f5a_pair(trunc_cut, "trunc")

    df_f, df_t = f5a_ctx["b"]["df"], tr_ctx["b"]["df"]
    sf_f = apl.load_strict_fund_cols(df_f["date"].astype(str).to_numpy(), df_f["code6"].astype(str).to_numpy(), full_cut)
    sf_t = apl.load_strict_fund_cols(df_t["date"].astype(str).to_numpy(), df_t["code6"].astype(str).to_numpy(), trunc_cut)

    rows, all_diffs = [], []
    row0, base_tr, base_t1, (sc0_f, tr0_f, br0_f, hd0_f) = eval_ctx_full(f5a_ctx, f5a_pctx, f5a_zf, sw1_map, full_cut)
    _, _, _, (sc0_t, tr0_t, br0_t, hd0_t) = eval_ctx_full(tr_ctx, tr_pctx, tr_zf, sw1_map, trunc_cut)
    t_ok0 = check_trunc(tr_ctx, tr_pctx, tr_zf, sw1_map, base_tr, trunc_cut)
    assert abs(row0["FULL_30x"] - 828.79) < 0.02 and abs(row0["VLT_30x"] - 6.81) < 0.02, row0
    row0.update({"id": "V0_BASE", "trunc_ok": t_ok0, "n_diff_all": 0, "n_diff_vlt": 0, "n_diff_2026": 0, "p_dev_bw": "0/0", "p_dev_pp": 0.0, "p_26_bw": "0/0", "p_26_pp": 0.0})
    rows.append(row0)
    print(f"  {'V0_BASE':26s} | DEV={row0['DEV5Y_30x']:6.2f}x 26={row0['OOS26_30x']:4.2f}x VLT={row0['VLT_30x']:4.2f}x FULL={row0['FULL_30x']:6.2f}x(120={row0['FULL_120x']:6.2f}x ex3={row0['FULL_ex3x']:6.2f}x mdd={row0['FULL_mdd']:5.1f}% cal={row0['FULL_cal']:4.2f}) | EW26={row0['EW_OOS26_30x']:4.2f}x | trunc={t_ok0}")

    # Part A: Strict PIT fund_cnt replacements
    for vid, mode in [("FC_STRICT_ALL", "all"), ("FC_STRICT_POL_ALL", "pol_only"), ("FC_STRICT_POL_KEEPSAFE", "pol_keep_safe")]:
        cf = build_strict_fc_ctx(f5a_ctx, sf_f["fc_strict"], full_cut, mode)
        ct = build_strict_fc_ctx(tr_ctx, sf_t["fc_strict"], trunc_cut, mode)
        row, tr_df, t1, _ = eval_ctx_full(cf, f5a_pctx, f5a_zf, sw1_map, full_cut)
        tok = check_trunc(ct, tr_pctx, tr_zf, sw1_map, tr_df, trunc_cut)
        diffs = rpit.diff_trades_full(vid, base_tr, tr_df)
        all_diffs.extend(diffs)
        p_dev = b1e.paired_top1_summary(base_t1, t1, c2.IS_LO, "2025-12-31")
        p_26 = b1e.paired_top1_summary(base_t1, t1, "2026-01-01", full_cut)
        row.update({
            "id": vid, "trunc_ok": tok, "n_diff_all": len(diffs),
            "n_diff_vlt": sum(1 for d in diffs if d["entry_date"] >= c2.VLT_LO),
            "n_diff_2026": sum(1 for d in diffs if d["entry_date"] >= "2026-01-01"),
            "p_dev_bw": f"{p_dev['better']}/{p_dev['worse']}", "p_dev_pp": p_dev["d_mean_pp"],
            "p_26_bw": f"{p_26['better']}/{p_26['worse']}", "p_26_pp": p_26["d_mean_pp"],
        })
        rows.append(row)
        print(f"  {vid:26s} | DEV={row['DEV5Y_30x']:6.2f}x 26={row['OOS26_30x']:4.2f}x VLT={row['VLT_30x']:4.2f}x FULL={row['FULL_30x']:6.2f}x(120={row['FULL_120x']:6.2f}x ex3={row['FULL_ex3x']:6.2f}x mdd={row['FULL_mdd']:5.1f}% cal={row['FULL_cal']:4.2f}) | EW26={row['EW_OOS26_30x']:4.2f}x | dDEV={row['n_diff_all']-row['n_diff_2026']} d26={row['n_diff_2026']} trunc={tok}")

    # Part B: top50_pm_curr_yr_cnt tests on F5A
    pm_f, pm_t = sf_f["pm_curr_yr"] >= 1.0, sf_t["pm_curr_yr"] >= 1.0
    pm_specs = [
        ("PM_CY_OFF_B3", lambda sc, br, pm: np.where((sc >= 95.0) & np.isin(br, ["SG", "PB", "US"]) & pm, sc + 3.0, sc)),
        ("PM_CY_POL_B3", lambda sc, br, pm: np.where((sc >= 95.0) & (br == "POL") & pm, sc + 3.0, sc)),
        ("PM_CY_ROT_M3", lambda sc, br, pm: np.where((sc >= 95.0) & (br == "ROT") & pm, np.maximum(sc - 3.0, 95.01), sc)),
        ("PM_CY_ALL_B3", lambda sc, br, pm: np.where((sc >= 95.0) & pm, sc + 3.0, sc)),
        ("PM_CY_US_B4", lambda sc, br, pm: np.where((sc >= 95.0) & (br == "US") & pm, sc + 4.0, sc)),
        ("PM_CY_PB_B4", lambda sc, br, pm: np.where((sc >= 95.0) & (br == "PB") & pm, sc + 4.0, sc)),
    ]
    for vid, fn in pm_specs:
        scf = fn(sc0_f, br0_f, pm_f)
        sct = fn(sc0_t, br0_t, pm_t)
        row, tr_df, t1, _ = eval_ctx_full(f5a_ctx, f5a_pctx, f5a_zf, sw1_map, full_cut, sc_ovr=scf)
        tok = check_trunc(tr_ctx, tr_pctx, tr_zf, sw1_map, tr_df, trunc_cut, sc_t=sct)
        diffs = rpit.diff_trades_full(vid, base_tr, tr_df)
        all_diffs.extend(diffs)
        p_dev = b1e.paired_top1_summary(base_t1, t1, c2.IS_LO, "2025-12-31")
        p_26 = b1e.paired_top1_summary(base_t1, t1, "2026-01-01", full_cut)
        row.update({
            "id": vid, "trunc_ok": tok, "n_diff_all": len(diffs),
            "n_diff_vlt": sum(1 for d in diffs if d["entry_date"] >= c2.VLT_LO),
            "n_diff_2026": sum(1 for d in diffs if d["entry_date"] >= "2026-01-01"),
            "p_dev_bw": f"{p_dev['better']}/{p_dev['worse']}", "p_dev_pp": p_dev["d_mean_pp"],
            "p_26_bw": f"{p_26['better']}/{p_26['worse']}", "p_26_pp": p_26["d_mean_pp"],
        })
        rows.append(row)
        print(f"  {vid:26s} | DEV={row['DEV5Y_30x']:6.2f}x 26={row['OOS26_30x']:4.2f}x VLT={row['VLT_30x']:4.2f}x FULL={row['FULL_30x']:6.2f}x(120={row['FULL_120x']:6.2f}x ex3={row['FULL_ex3x']:6.2f}x mdd={row['FULL_mdd']:5.1f}% cal={row['FULL_cal']:4.2f}) | EW26={row['EW_OOS26_30x']:4.2f}x | dDEV={row['n_diff_all']-row['n_diff_2026']} d26={row['n_diff_2026']} trunc={tok}")

    pd.DataFrame(rows).to_csv(OUT_DIR / "step2_strict_fund_results.csv", index=False)
    diff_df = pd.DataFrame(all_diffs)
    diff_df.to_csv(OUT_DIR / "step2_strict_fund_trade_diffs.csv", index=False)
    # Enrich FC_STRICT_ALL diffs with old_fc, strict_fc, lasa
    if not diff_df.empty:
        lu = pd.DataFrame({
            "signal_date": df_f["date"].astype(str), "code": df_f["code6"].astype(str).str.zfill(6),
            "old_fc": pd.to_numeric(df_f["fund_cnt"], errors="coerce"), "strict_fc": sf_f["fc_strict"],
            "lasa": pd.to_numeric(df_f["lhb_lasa_buy_pct"], errors="coerce"),
        }).drop_duplicates(["signal_date", "code"])
        fc_d = diff_df[diff_df["variant"] == "FC_STRICT_ALL"].merge(lu, on=["signal_date", "code"], how="left")
        fc_d.to_csv(OUT_DIR / "strict_fc_all_trade_diffs_enriched.csv", index=False)
        print("\n=== FC_STRICT_ALL Trade Diffs (DEV + OOS26) ===")
        print(fc_d.to_string())
    print(f"Done Step 2 in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
