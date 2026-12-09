#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_branch_solo_and_joint_ablation.py — Per-branch solo sims + Joint L4.7 (F5A) ablation & trunc."""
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
from step2_strict_pit_fund_audit import check_trunc, eval_ctx_full  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def build_att_bundle(ctx: dict[str, Any], cutoff: str) -> dict[str, np.ndarray]:
    """Attach strictly PIT <= cutoff attention & strict-fund arrays aligned to ctx['b']['df']."""
    df = ctx["b"]["df"]
    n = len(df)
    ds = df["date"].astype(str).to_numpy()
    c6 = df["code6"].astype(str).str.zfill(6).to_numpy()
    # Compute on all rows with sc0 > -1e8 or in_w8==1? Computing on sc0 >= 75.0 (plus all US/PB/SG) covers all candidates!
    # Wait: compute on ALL sc0 >= 75.0 or cand_pool rows (in_w8 or sc0>-1e8) takes ~5s!
    m_work = (ctx["b"]["sc0"] >= 75.0) | (pd.to_numeric(df["in_w8"], errors="coerce").fillna(0).to_numpy() == 1)
    idx_w = np.flatnonzero(m_work).astype(np.int32)

    sf_pq = pd.read_parquet(apl.SF_PQ, columns=["date", "code6", "real_free_mcap_yi", "float_mv_yi"], filters=[("date", "<=", cutoff)])
    sf_pq["date"] = sf_pq["date"].astype(str).str[:10]
    sf_pq["code6"] = sf_pq["code6"].astype(str).str[:6].str.zfill(6)
    keys = pd.DataFrame({"date": ds[idx_w], "code6": c6[idx_w]})
    m_rf = keys.merge(sf_pq.drop_duplicates(["date", "code6"]), on=["date", "code6"], how="left")
    rfm = np.full(n, 50.0, dtype=np.float32)
    r_v = pd.to_numeric(m_rf["real_free_mcap_yi"], errors="coerce").to_numpy(np.float32)
    f_v = pd.to_numeric(m_rf["float_mv_yi"], errors="coerce").to_numpy(np.float32)
    rfm[idx_w] = np.where(np.isfinite(r_v) & (r_v >= 1.0), r_v, np.where(np.isfinite(f_v), f_v, 50.0))

    hn = apl.attach_holder_num_pit(ds, c6, idx_w, cutoff)
    bt = apl.attach_block_trade_pit(ds, c6, idx_w, rfm, cutoff)
    sv, _ = apl.attach_inst_survey_pit(ds, c6, idx_w, cutoff)
    sf = apl.load_strict_fund_cols(ds, c6, cutoff)

    listed = pd.to_numeric(df["listed_days"], errors="coerce").fillna(999.0).to_numpy(np.float32)
    no_ipo = (hn["hn_pre_num"] >= 100.0) & (listed >= 120.0)
    hn_clean = np.where(no_ipo, hn["hn_chg_pct"], np.nan).astype(np.float32)
    old_fc = pd.to_numeric(df["fund_cnt"], errors="coerce").fillna(0.0).to_numpy(np.float32)
    return {**hn, **bt, **sv, **sf, "hn_clean": hn_clean, "old_fc": old_fc}


def apply_att_mod(
    vid: str, sc0: np.ndarray, br0: np.ndarray, tr0: np.ndarray, hd0: np.ndarray, ab: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sc = sc0.astype(np.float64, copy=True)
    br = br0.copy()
    tr = tr0.copy()
    hd = hd0.copy()
    elig = sc >= 95.0

    def _cadd(mask: np.ndarray, d: np.ndarray | float) -> None:
        val = d[mask] if np.ndim(d) > 0 else d
        sc[mask] = np.maximum(sc[mask] + val, 95.01)

    if vid in ("V0_BASE", "POL_BASE", "US_BASE", "PB_BASE", "SG_BASE", "ROT_BASE"):
        return sc, br, tr, hd
    if vid in ("POL_BT_IB30_VETO", "J_POL_BT_IB30_VETO"):
        sc[elig & (br == "POL") & (ab["bt_inst_buy_30d"] == 1)] = -1e9
    elif vid in ("POL_BT_IB30_M5U", "J_POL_BT_IB30_M5U"):
        m = elig & (br == "POL") & (ab["bt_inst_buy_30d"] == 1)
        sc[m] -= 5.0
    elif vid in ("POL_BT_IB30_M4C", "J_POL_BT_IB30_M4C"):
        _cadd(elig & (br == "POL") & (ab["bt_inst_buy_30d"] == 1), -4.0)
    elif vid == "POL_HN_FRESH_B3C":
        _cadd(elig & (br == "POL") & (ab["hn_fresh60_dec5"] == 1), 3.0)
    elif vid == "POL_FC_STR_VETO0":
        sc[elig & (br == "POL") & (ab["fc_strict"] == 0)] = -1e9
    elif vid in ("US_SV30_B4C", "J_US_SV30_B4C"):
        bon = np.where(ab["sv_cnt_30d"] >= 2, 4.0, np.where(ab["sv_cnt_30d"] == 1, 2.0, 0.0))
        _cadd(elig & (br == "US"), bon)
    elif vid in ("US_SV30_ORG20_B4", "J_US_SV30_ORG20_T1", "J_US_SV30_ORG20_B4"):
        m = elig & (br == "US") & (ab["sv_org_30d"] >= 20)
        _cadd(m, 4.0)
        if vid == "J_US_SV30_ORG20_T1":
            tr[m] += 1
    elif vid in ("US_SV90_ZERO_VETO", "J_US_SV90_ZERO_VETO"):
        sc[elig & (br == "US") & (ab["sv_cnt_90d"] == 0)] = -1e9
    elif vid == "US_SV90_ZERO_M4U":
        sc[elig & (br == "US") & (ab["sv_cnt_90d"] == 0)] -= 4.0
    elif vid in ("US_SV30_RESCUE88", "J_US_SV30_RESCUE88"):
        m = (sc >= 88.0) & (sc < 95.0) & (br == "US") & (ab["sv_org_30d"] >= 20)
        sc[m] = 95.01
        tr[m] = 0
    elif vid == "US_PM_CY_B3":
        _cadd(elig & (br == "US") & (ab["pm_curr_yr"] >= 1), 3.0)
    elif vid in ("PB_HN_CONC_B4", "J_PB_HN_CONC_B4"):
        _cadd(elig & (br == "PB") & (ab["hn_clean"] <= -5.0), 4.0)
    elif vid in ("PB_HN_DISP10_VETO", "J_PB_HN_DISP10_VETO"):
        sc[elig & (br == "PB") & (ab["hn_clean"] >= 10.0)] = -1e9
    elif vid in ("PB_HN_DISP10_M5U", "J_PB_HN_DISP10_M5U"):
        sc[elig & (br == "PB") & (ab["hn_clean"] >= 10.0)] -= 5.0
    elif vid == "PB_HN_CONSEC2_B3":
        _cadd(elig & (br == "PB") & (ab["hn_consec2_dec"] == 1), 3.0)
    elif vid in ("PB_HN_CONC_DISP_C", "J_PB_HN_CONC_DISP_C"):
        m = elig & (br == "PB")
        d = np.where(ab["hn_clean"] <= -5.0, 3.0, np.where(ab["hn_clean"] >= 10.0, -3.0, 0.0))
        _cadd(m, d)
    elif vid == "PB_BT_LOWDISC_B3":
        _cadd(elig & (br == "PB") & (ab["bt_inst_lowdisc_60d"] == 1), 3.0)
    elif vid in ("PB_PM_CY_B3", "J_PB_PM_CY_B3"):
        _cadd(elig & (br == "PB") & (ab["pm_curr_yr"] >= 1), 3.0)
    elif vid == "SG_BT_NOBT_B3":
        _cadd(elig & (br == "SG") & (ab["bt_cnt_60d"] == 0), 3.0)
    elif vid == "SG_PM_CY_B3":
        _cadd(elig & (br == "SG") & (ab["pm_curr_yr"] >= 1), 3.0)
    elif vid in ("ROT_BT_ILOW30_M4C", "J_ROT_BT_ILOW30_M4C"):
        _cadd(elig & (br == "ROT") & (ab["bt_inst_lowdisc_30d"] == 1), -4.0)
    elif vid in ("ROT_BT_ILOW30_VETO", "J_ROT_BT_ILOW30_VETO"):
        sc[elig & (br == "ROT") & (ab["bt_inst_lowdisc_30d"] == 1)] = -1e9
    elif vid in ("ROT_SV30_CNT2_B3", "J_ROT_SV30_CNT2_B3"):
        _cadd(elig & (br == "ROT") & (ab["sv_cnt_30d"] >= 2), 3.0)
    elif vid in ("ROT_PM_CY_M3C", "J_ROT_PM_CY_M3C"):
        _cadd(elig & (br == "ROT") & (ab["pm_curr_yr"] >= 1), -3.0)
    elif vid == "J_ALL_BT_IB30_M4C":
        _cadd(elig & (ab["bt_inst_buy_30d"] == 1), -4.0)
    elif vid == "J_COMBO_SOFT":
        _cadd(elig & (br == "POL") & (ab["bt_inst_buy_30d"] == 1), -4.0)
        bon_u = np.where(ab["sv_cnt_30d"] >= 2, 4.0, np.where(ab["sv_cnt_30d"] == 1, 2.0, 0.0))
        _cadd(elig & (br == "US"), bon_u)
        d_pb = np.where(ab["hn_clean"] <= -5.0, 3.0, np.where(ab["hn_clean"] >= 10.0, -3.0, 0.0))
        _cadd(elig & (br == "PB"), d_pb)
        _cadd(elig & (br == "ROT") & (ab["bt_inst_lowdisc_30d"] == 1), -4.0)
    elif vid == "J_COMBO_SURGICAL":
        sc[elig & (br == "POL") & (ab["bt_inst_buy_30d"] == 1)] -= 5.0
        bon_u = np.where(ab["sv_cnt_30d"] >= 2, 4.0, np.where(ab["sv_cnt_30d"] == 1, 2.0, 0.0))
        _cadd(elig & (br == "US"), bon_u)
        sc[elig & (br == "PB") & (ab["hn_clean"] >= 10.0)] = -1e9
        _cadd(elig & (br == "ROT") & (ab["bt_inst_lowdisc_30d"] == 1), -4.0)
    else:
        raise ValueError(vid)
    return sc, br, tr, hd


def eval_solo_branch(ctx: dict[str, Any], sw1_map: dict[str, str], cutoff: str, br_name: str, sc: np.ndarray, br: np.ndarray, tr: np.ndarray, hd: np.ndarray) -> dict[str, Any]:
    sc_b = np.where(br == br_name, sc, -1e9)
    sp = c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    qd = p2c.build_l45_queue(ctx["b"], sc_b, tr, int(sp["cfg"].get("top_k", 999)), sp, ctx["rmaps"], cutoff, hd_arr=hd, br_arr=br)
    vf = lambda top: (str(top["branch"]) == "ROT") and (sw1_map.get(str(top["code"]).zfill(6), "") in rpit.CONS_SW1)
    r30 = rpit.run_l47_sim_h4(ctx, qd, c2.IS_LO, cutoff, 30.0, 95.0, vf, None)
    r120 = rpit.run_l47_sim_h4(ctx, qd, c2.IS_LO, cutoff, 120.0, 95.0, vf, None)
    r26 = rpit.run_l47_sim_h4(ctx, qd, "2026-01-01", cutoff, 30.0, 95.0, vf, None)
    rew30 = b1e.eval_daily_ew_top1(ctx, qd, c2.IS_LO, cutoff, 30.0, 95.0, vf)
    m26s = p2c.slice_d15_metrics(r26, "2026-01-01", cutoff, True)
    return {
        "branch": br_name,
        **b1e.extract_period_row(r30, r120, c2.IS_LO, "2025-12-31", "DEV5Y"),
        **b1e.extract_period_row(r30, r120, "2026-01-01", cutoff, "OOS26"),
        "OOS26_solo_30x": round(m26s["mult"], 2), "OOS26_solo_n": int(m26s["n"]),
        **b1e.extract_period_row(r30, r120, c2.IS_LO, cutoff, "FULL"),
        "EW_DEV_30x": round(p2c.slice_d15_metrics(rew30, c2.IS_LO, "2025-12-31", True)["mult"], 2),
        "EW_26_30x": round(p2c.slice_d15_metrics(rew30, "2026-01-01", cutoff, True)["mult"], 2),
    }


SOLO_SPECS = {
    "POL": ["POL_BASE", "POL_BT_IB30_M4C", "POL_BT_IB30_M5U", "POL_BT_IB30_VETO", "POL_HN_FRESH_B3C", "POL_FC_STR_VETO0"],
    "US": ["US_BASE", "US_SV30_B4C", "US_SV30_ORG20_B4", "US_SV90_ZERO_M4U", "US_SV90_ZERO_VETO", "US_SV30_RESCUE88", "US_PM_CY_B3"],
    "PB": ["PB_BASE", "PB_HN_CONC_B4", "PB_HN_DISP10_M5U", "PB_HN_DISP10_VETO", "PB_HN_CONSEC2_B3", "PB_HN_CONC_DISP_C", "PB_BT_LOWDISC_B3", "PB_PM_CY_B3"],
    "SG": ["SG_BASE", "SG_BT_NOBT_B3", "SG_PM_CY_B3"],
    "ROT": ["ROT_BASE", "ROT_BT_ILOW30_M4C", "ROT_BT_ILOW30_VETO", "ROT_SV30_CNT2_B3", "ROT_PM_CY_M3C"],
}

JOINT_SPECS = [
    "V0_BASE",
    "J_POL_BT_IB30_M4C", "J_POL_BT_IB30_M5U", "J_POL_BT_IB30_VETO",
    "J_US_SV30_B4C", "J_US_SV30_ORG20_B4", "J_US_SV30_ORG20_T1", "J_US_SV90_ZERO_VETO", "J_US_SV30_RESCUE88",
    "J_PB_HN_CONC_B4", "J_PB_HN_CONC_DISP_C", "J_PB_HN_DISP10_M5U", "J_PB_HN_DISP10_VETO", "J_PB_PM_CY_B3",
    "J_ROT_BT_ILOW30_M4C", "J_ROT_BT_ILOW30_VETO", "J_ROT_SV30_CNT2_B3", "J_ROT_PM_CY_M3C",
    "J_ALL_BT_IB30_M4C", "J_COMBO_SOFT", "J_COMBO_SURGICAL",
]


def main() -> None:
    t0 = time.time()
    full_cut, trunc_cut = c2.VLT_HI, "2024-12-31"
    tm = pd.read_parquet(ulib.DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "sw1"])
    sw1_map = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw1"].astype(str)))

    _, (f5a_ctx, f5a_pctx, f5a_zf) = rb1.build_f5a_pair(full_cut, "full")
    _, (tr_ctx, tr_pctx, tr_zf) = rb1.build_f5a_pair(trunc_cut, "trunc")

    sp = c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    pf_cfg = c2.build_pf_specs()["PF7b_PM0_CounterGate"]
    sc0_f, tr0_f, _, br0_f, hd0_f = c2.apply_l47_scheme(f5a_ctx, f5a_pctx, sp, pf_cfg, abl=rpit.SLIM4)
    sc0_f = s2.apply_zsxq_overlay(sc0_f, br0_f, f5a_zf, rpit.ZCFG)
    sc0_t, tr0_t, _, br0_t, hd0_t = c2.apply_l47_scheme(tr_ctx, tr_pctx, sp, pf_cfg, abl=rpit.SLIM4)
    sc0_t = s2.apply_zsxq_overlay(sc0_t, br0_t, tr_zf, rpit.ZCFG)

    ab_f = build_att_bundle(f5a_ctx, full_cut)
    ab_t = build_att_bundle(tr_ctx, trunc_cut)

    # 1. Per-branch solo simulations
    solo_rows = []
    print("=== PART 1: PER-BRANCH SOLO SIMULATIONS ===")
    for br_nm, vids in SOLO_SPECS.items():
        for vid in vids:
            sc_s, br_s, tr_s, hd_s = apply_att_mod(vid, sc0_f, br0_f, tr0_f, hd0_f, ab_f)
            r = eval_solo_branch(f5a_ctx, sw1_map, full_cut, br_nm, sc_s, br_s, tr_s, hd_s)
            r["id"] = vid
            solo_rows.append(r)
            print(f"  {vid:22s} | DEV={r['DEV5Y_30x']:5.2f}x(n={r['DEV5Y_n']:3d},wr={r['DEV5Y_wr']:4.1f}%) OOS26={r['OOS26_solo_30x']:4.2f}x(n={r['OOS26_solo_n']:2d}) FULL={r['FULL_30x']:5.2f}x(120={r['FULL_120x']:5.2f}x mdd={r['FULL_mdd']:5.1f}%) | EW_DEV={r['EW_DEV_30x']:5.2f}x EW_26={r['EW_26_30x']:4.2f}x")
    pd.DataFrame(solo_rows).to_csv(OUT_DIR / "step3_branch_solo_sims.csv", index=False)

    # 2. Joint L4.7 ablation + trunc verification
    print("\n=== PART 2: JOINT L4.7 (F5A) ABLATION + TRUNC ===")
    j_rows, all_diffs = [], []
    base_tr = base_t1 = None
    for vid in JOINT_SPECS:
        sc_f, br_f, tr_f, hd_f = apply_att_mod(vid, sc0_f, br0_f, tr0_f, hd0_f, ab_f)
        sc_t, br_t, tr_t, hd_t = apply_att_mod(vid, sc0_t, br0_t, tr0_t, hd0_t, ab_t)
        row, tr_df, t1, _ = eval_ctx_full(f5a_ctx, f5a_pctx, f5a_zf, sw1_map, full_cut, sc_f, br_f, tr_f, hd_f)
        tok = check_trunc(tr_ctx, tr_pctx, tr_zf, sw1_map, tr_df, trunc_cut, sc_t, br_t, tr_t, hd_t)
        if vid == "V0_BASE":
            base_tr, base_t1 = tr_df, t1
            assert abs(row["FULL_30x"] - 828.79) < 0.02 and abs(row["VLT_30x"] - 6.81) < 0.02, row
            diffs = []
        else:
            diffs = rpit.diff_trades_full(vid, base_tr, tr_df)
            all_diffs.extend(diffs)
        p_dev = b1e.paired_top1_summary(base_t1, t1, c2.IS_LO, "2025-12-31")
        p_vlt = b1e.paired_top1_summary(base_t1, t1, c2.VLT_LO, full_cut)
        p_26 = b1e.paired_top1_summary(base_t1, t1, "2026-01-01", full_cut)
        row.update({
            "id": vid, "trunc_ok": tok,
            "n_diff_all": len(diffs),
            "n_diff_vlt": sum(1 for d in diffs if d["entry_date"] >= c2.VLT_LO),
            "n_diff_2026": sum(1 for d in diffs if d["entry_date"] >= "2026-01-01"),
            "p_dev_bw": f"{p_dev['better']}/{p_dev['worse']}", "p_dev_pp": p_dev["d_mean_pp"],
            "p_vlt_bw": f"{p_vlt['better']}/{p_vlt['worse']}", "p_vlt_pp": p_vlt["d_mean_pp"],
            "p_26_bw": f"{p_26['better']}/{p_26['worse']}", "p_26_pp": p_26["d_mean_pp"],
        })
        j_rows.append(row)
        print(
            f"  {vid:22s} | DEV={row['DEV5Y_30x']:6.2f}x 26={row['OOS26_30x']:4.2f}x VLT={row['VLT_30x']:4.2f}x "
            f"FULL={row['FULL_30x']:6.2f}x(120={row['FULL_120x']:6.2f}x ex3={row['FULL_ex3x']:6.2f}x mdd={row['FULL_mdd']:5.1f}% cal={row['FULL_cal']:4.2f}) "
            f"| EW_DEV={row['EW_DEV5Y_30x']:5.2f}x EW_26={row['EW_OOS26_30x']:4.2f}x | dDEV={row['n_diff_all']-row['n_diff_2026']} d26={row['n_diff_2026']} trunc={tok}"
        )

    pd.DataFrame(j_rows).to_csv(OUT_DIR / "step3_l47_joint_ablation.csv", index=False)
    pd.DataFrame(all_diffs).to_csv(OUT_DIR / "step3_joint_trade_diffs.csv", index=False)
    print(f"Done Step 3 in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
