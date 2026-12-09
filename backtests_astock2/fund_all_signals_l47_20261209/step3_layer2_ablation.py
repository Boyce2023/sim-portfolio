#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_layer2_ablation.py — Layer 2 L4.7 (F5A 828.79x / OOS 6.81x) ablation & trunc audit."""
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
sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/seesaw_b_end_joint_20261209"))

import fund_pit_lib as fpl  # noqa: E402
import run_block1_l47_joint as rb1  # noqa: E402
import block1_eval_lib as b1e  # noqa: E402
import l47_common as c2  # noqa: E402
import pol_t2_common as p2c  # noqa: E402
import step2_s2_zsxq as s2  # noqa: E402
import rolling_pit_bt_lib as rpit  # noqa: E402
import us_chain_split_lib as ulib  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def build_row_fund_bundle(ctx: dict[str, Any], cutoff: str) -> dict[str, np.ndarray]:
    """Attach strictly PIT <= cutoff fund & PM arrays aligned to every row of ctx['b']['df']."""
    b = ctx["b"]
    df, px = b["df"], b["px"]
    cal, codes = px["dates"], px["codes"]
    T = int(px["T"])
    ti = np.clip(df["sig_ti"].to_numpy(np.int32), 0, T - 1)
    jj = df["j"].to_numpy(np.int32)

    sf = fpl.load_sf_chip_mats(cal, codes, cutoff)
    fh = fpl.build_fh_daily_mats(cal, codes, sf["active"], sf["rfm"], cutoff)
    pm = fpl.build_pm_daily_mats(cal, codes, cutoff)

    def _d(col: str, default: float = 0.0) -> np.ndarray:
        v = pd.to_numeric(df[col], errors="coerce").to_numpy(np.float32)
        return np.where(np.isfinite(v), v, np.float32(default))

    return {
        "fc_cur": fh["fc_cur"][ti, jj],
        "fc_pct": fh["fc_cur_pct_mkt"][ti, jj],
        "fc_full": fh["fc_full"][ti, jj],
        "fc_full_pct": fh["fc_full_pct_mkt"][ti, jj],
        "fc_yoy_log": fh["fc_yoy_log"][ti, jj],
        "hp_yoy": fh["hp_yoy"][ti, jj],
        "sh_yoy_log": fh["sh_yoy_log"][ti, jj],
        "mv_rfm_pct": fh["mv_rfm_cur_pct_mkt"][ti, jj],
        "mv_rfm_full": fh["mv_rfm_full"][ti, jj],
        "pm_hold": pm["pm_hold"][ti, jj],
        "pm_nh": pm["pm_nh"][ti, jj],
        "pm_new": pm["pm_new"][ti, jj],
        "pm_sum_w": pm["pm_sum_w"][ti, jj],
        "pm_wchg_pp": pm["pm_wchg_pp"][ti, jj],
        "amt20": sf["amt20"][ti, jj],
        "bps": _d("stk_amt_mkt_bps", 0.0),
        "listed_days": _d("listed_days", 999.0),
        "w10_fc": _d("fund_cnt", 0.0),
    }


def apply_fund_variant(
    vid: str, sc0: np.ndarray, br: np.ndarray, tr0: np.ndarray, fb: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (sc_mod, tr_mod, tie_eps). Note tie_eps>0 injects small tie-break via score."""
    sc = sc0.astype(np.float64, copy=True)
    tr = tr0.copy()
    elig = sc >= 95.0
    is_pol = br == "POL"
    is_np = ~is_pol
    is_off = np.isin(br, ["SG", "PB", "US"])
    is_rot = br == "ROT"

    def _clamp_add(mask: np.ndarray, delta: np.ndarray | float) -> None:
        sc[mask] = np.maximum(sc[mask] + np.asarray(delta)[mask] if np.ndim(delta) > 0 else sc[mask] + delta, 95.01)

    if vid == "V0_BASE":
        return sc, tr, 0.0

    # --- Family A: Same-caliber YoY acceleration ---
    no_ipo = fb["listed_days"] >= 365.0
    fyl_norm = np.where(no_ipo, np.clip((fb["fc_yoy_log"] - 0.30) / 1.0, -1.0, 1.0), 0.0)
    if vid == "A1_FYL_POL_C3":
        _clamp_add(elig & is_pol, 3.0 * fyl_norm)
    elif vid == "A1u_FYL_POL_U3":
        m = elig & is_pol
        sc[m] += 3.0 * fyl_norm[m]
    elif vid == "A2_FYL_ALL_C3":
        _clamp_add(elig, 3.0 * fyl_norm)
    elif vid == "A3_FYL_TIE":
        _clamp_add(elig, 0.5 * fyl_norm)
    elif vid == "A4_SHYOY_POL_C3":
        sh_n = np.where(no_ipo, np.clip(fb["sh_yoy_log"] / 1.2, -1.0, 1.0), 0.0)
        _clamp_add(elig & is_pol, 3.0 * sh_n)
    elif vid == "A5_HPYOY_POL_C3":
        hp_n = np.where(no_ipo, np.clip(fb["hp_yoy"] / 2.0, -1.0, 1.0), 0.0)
        _clamp_add(elig & is_pol, 3.0 * hp_n)

    # --- Family B: Concentration (mv/rfm) & Broad Crowding Decay ---
    elif vid == "B1_MV_RFM_FULL_POL_C3":
        m_v = np.nan_to_num(fb["mv_rfm_full"], nan=0.0)
        adj = np.clip((m_v - 15.0) / 25.0, -0.67, 1.0) * 3.0
        _clamp_add(elig & is_pol, adj)
    elif vid == "B2_MV_RFM_PCT_ALL_C3":
        pct = np.nan_to_num(fb["mv_rfm_pct"], nan=0.5)
        _clamp_add(elig, (pct - 0.5) * 6.0)
    elif vid == "B3_CROWD_Q85_PM0_C35":
        cr = elig & (np.nan_to_num(fb["fc_pct"], nan=0.5) >= 0.85) & (fb["pm_nh"] == 0)
        _clamp_add(cr, -3.5)
    elif vid == "B4_W4B1_CROWD350_C35":
        cr_pen = np.clip((fb["fc_full"] - 350.0) / 200.0, 0.0, 1.0) * (br != "PB") * (fb["pm_nh"] == 0)
        _clamp_add(elig, -3.5 * cr_pen)
    elif vid == "B5_LOW_FC_POL_C3":
        # Layer 1 DEV5Y showed Q1 low fc outperformed Q5 in PASS95_POL
        pct = np.nan_to_num(fb["fc_pct"], nan=0.5)
        _clamp_add(elig & is_pol, (0.5 - pct) * 6.0)

    # --- Family C: Top-50 Active PM (Offense boost vs ROT penalty) ---
    elif vid == "C1_PM_OFFENSE_C3":
        bon = np.where(fb["pm_hold"] >= 2.0, 3.0, np.where(fb["pm_hold"] >= 1.0, 1.5, 0.0))
        _clamp_add(elig & is_off, bon)
    elif vid == "C2_PM_NH_OFFENSE_C4":
        bon = np.where(fb["pm_nh"] >= 2.0, 4.0, np.where(fb["pm_nh"] >= 1.0, 2.5, 0.0))
        _clamp_add(elig & is_off, bon)
    elif vid == "C3_PM_OFF_TIE":
        bon = np.where(fb["pm_hold"] >= 1.0, 1.0, 0.0)
        _clamp_add(elig & is_off, bon)
    elif vid == "C4_PM_ROT_PEN_C3":
        _clamp_add(elig & is_rot & (fb["pm_hold"] >= 2.0), -3.0)
    elif vid == "C5_PM_ALL_C3":
        bon = np.where(fb["pm_hold"] >= 2.0, 3.0, np.where(fb["pm_hold"] >= 1.0, 1.5, 0.0))
        _clamp_add(elig, bon)

    # --- Family D: Stealth Inst (冷门机构) vs Hot Crowded (大中军/新股) ---
    elif vid == "D1_STEALTH_MV_C3":
        mv_hi = np.nan_to_num(fb["mv_rfm_pct"], nan=0.0) >= 0.70
        cold = fb["bps"] < 10.0
        hot = fb["bps"] >= 15.0
        _clamp_add(elig & mv_hi & cold, 3.0)
        _clamp_add(elig & hot & (fb["pm_nh"] == 0), -2.5)
    elif vid == "D2_STEALTH_PM_POL_C3":
        cold = np.nan_to_num(fb["amt20"], nan=99.0) < 10.0
        _clamp_add(elig & is_pol & (fb["pm_hold"] >= 1.0) & cold, 3.0)
        _clamp_add(elig & is_pol & (fb["pm_hold"] >= 1.0) & (~cold), -2.0)
    elif vid == "D3_NO_IPO_FYL_C3":
        _clamp_add(elig & (~no_ipo), -3.0)
        _clamp_add(elig & no_ipo & (fb["fc_yoy_log"] >= 0.5), 2.5)
    elif vid == "D4_HOT_CROWD_VETO":
        drop = elig & (np.nan_to_num(fb["fc_pct"], nan=0.0) >= 0.90) & (fb["bps"] >= 25.0) & (fb["pm_nh"] == 0)
        sc[drop] = -1e9
    elif vid == "D5_COMBO_OFFPM_ROTPEN_CROWD":
        # Combine cleanest DEV hypotheses: offense pm_nh boost + ROT pm>=2 penalty + broad passive crowding penalty
        _clamp_add(elig & is_off & (fb["pm_nh"] >= 1.0), 3.0)
        _clamp_add(elig & is_rot & (fb["pm_hold"] >= 2.0), -3.0)
        cr = elig & (np.nan_to_num(fb["fc_pct"], nan=0.5) >= 0.85) & (fb["pm_nh"] == 0)
        _clamp_add(cr, -3.0)

    # --- Family E: Fix POL raw fund_cnt scale with synced caliber pct ---
    elif vid == "E1_POL_SYNC_FC_PCT":
        old_t = p2c.pwl(fb["w10_fc"], [8.0, 30.0, 90.0], [5.0, 11.0, 17.0])
        new_t = p2c.pwl(np.nan_to_num(fb["fc_pct"], nan=0.5), [0.30, 0.60, 0.90], [5.0, 11.0, 17.0])
        _clamp_add(elig & is_pol, new_t - old_t)
    else:
        raise ValueError(vid)

    return sc, tr, 0.0


VARIANTS = [
    "V0_BASE",
    "A1_FYL_POL_C3", "A1u_FYL_POL_U3", "A2_FYL_ALL_C3", "A3_FYL_TIE", "A4_SHYOY_POL_C3", "A5_HPYOY_POL_C3",
    "B1_MV_RFM_FULL_POL_C3", "B2_MV_RFM_PCT_ALL_C3", "B3_CROWD_Q85_PM0_C35", "B4_W4B1_CROWD350_C35", "B5_LOW_FC_POL_C3",
    "C1_PM_OFFENSE_C3", "C2_PM_NH_OFFENSE_C4", "C3_PM_OFF_TIE", "C4_PM_ROT_PEN_C3", "C5_PM_ALL_C3",
    "D1_STEALTH_MV_C3", "D2_STEALTH_PM_POL_C3", "D3_NO_IPO_FYL_C3", "D4_HOT_CROWD_VETO", "D5_COMBO_OFFPM_ROTPEN_CROWD",
    "E1_POL_SYNC_FC_PCT",
]


def eval_on_ctx(ctx: dict[str, Any], sw1_map: dict[str, str], full_cut: str, sc: np.ndarray, tr: np.ndarray, br: np.ndarray, hd: np.ndarray):
    b = ctx["b"]
    sp = c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    qd = p2c.build_l45_queue(b, sc, tr, int(sp["cfg"].get("top_k", 999)), sp, ctx["rmaps"], full_cut, hd_arr=hd, br_arr=br)
    vf = lambda top: (str(top["branch"]) == "ROT") and (sw1_map.get(str(top["code"]).zfill(6), "") in rpit.CONS_SW1)
    r30 = rpit.run_l47_sim_h4(ctx, qd, c2.IS_LO, full_cut, 30.0, 95.0, vf, None)
    r120 = rpit.run_l47_sim_h4(ctx, qd, c2.IS_LO, full_cut, 120.0, 95.0, vf, None)
    r26 = rpit.run_l47_sim_h4(ctx, qd, "2026-01-01", full_cut, 30.0, 95.0, vf, None)
    rew30 = b1e.eval_daily_ew_top1(ctx, qd, c2.IS_LO, full_cut, 30.0, 95.0, vf)
    rew120 = b1e.eval_daily_ew_top1(ctx, qd, c2.IS_LO, full_cut, 120.0, 95.0, vf)
    m26s = p2c.slice_d15_metrics(r26, "2026-01-01", full_cut, True)
    row = {
        **b1e.extract_period_row(r30, r120, c2.IS_LO, "2025-12-31", "DEV5Y"),
        **b1e.extract_period_row(r30, r120, "2026-01-01", full_cut, "OOS26"),
        "OOS26_solo_30x": round(m26s["mult"], 2), "OOS26_solo_n": int(m26s["n"]),
        **b1e.extract_period_row(r30, r120, c2.VLT_LO, full_cut, "VLT"),
        **b1e.extract_period_row(r30, r120, c2.IS_LO, full_cut, "FULL"),
        **b1e.extract_period_row(rew30, rew120, c2.IS_LO, "2025-12-31", "EW_DEV5Y"),
        **b1e.extract_period_row(rew30, rew120, "2026-01-01", full_cut, "EW_OOS26"),
        **b1e.extract_period_row(rew30, rew120, c2.VLT_LO, full_cut, "EW_VLT"),
        **b1e.extract_period_row(rew30, rew120, c2.IS_LO, full_cut, "EW_FULL"),
    }
    return row, r30["trades"], rew30["top1_map"]


def main() -> None:
    t0 = time.time()
    full_cut, trunc_cut = c2.VLT_HI, "2024-12-31"
    tm = pd.read_parquet(ulib.DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "sw1"])
    sw1_map = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw1"].astype(str)))

    _, (f5a_ctx, f5a_pctx, f5a_zf) = rb1.build_f5a_pair(full_cut, "full")
    _, (tr_ctx, tr_pctx, tr_zf) = rb1.build_f5a_pair(trunc_cut, "trunc")

    sp = c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    pf_cfg = c2.build_pf_specs()["PF7b_PM0_CounterGate"]
    sc0_f, tr0_f, _, br_f, hd_f = c2.apply_l47_scheme(f5a_ctx, f5a_pctx, sp, pf_cfg, abl=rpit.SLIM4)
    sc0_f = s2.apply_zsxq_overlay(sc0_f, br_f, f5a_zf, rpit.ZCFG)
    sc0_t, tr0_t, _, br_t, hd_t = c2.apply_l47_scheme(tr_ctx, tr_pctx, sp, pf_cfg, abl=rpit.SLIM4)
    sc0_t = s2.apply_zsxq_overlay(sc0_t, br_t, tr_zf, rpit.ZCFG)

    fb_f = build_row_fund_bundle(f5a_ctx, full_cut)
    fb_t = build_row_fund_bundle(tr_ctx, trunc_cut)

    rows, all_diffs = [], []
    base_tr = base_t1map = None
    vf = lambda top: (str(top["branch"]) == "ROT") and (sw1_map.get(str(top["code"]).zfill(6), "") in rpit.CONS_SW1)

    for vid in VARIANTS:
        sc_f, tr_f, _ = apply_fund_variant(vid, sc0_f, br_f, tr0_f, fb_f)
        sc_t, tr_t, _ = apply_fund_variant(vid, sc0_t, br_t, tr0_t, fb_t)
        row, tr_df, t1map = eval_on_ctx(f5a_ctx, sw1_map, full_cut, sc_f, tr_f, br_f, hd_f)

        qd_t = p2c.build_l45_queue(tr_ctx["b"], sc_t, tr_t, int(sp["cfg"].get("top_k", 999)), sp, tr_ctx["rmaps"], trunc_cut, hd_arr=hd_t, br_arr=br_t)
        rt = rpit.run_l47_sim_h4(tr_ctx, qd_t, c2.IS_LO, trunc_cut, 30.0, 95.0, vf, None)["trades"].reset_index(drop=True)
        tf24 = tr_df[tr_df["entry_date"] <= trunc_cut].reset_index(drop=True)
        trunc_ok = (len(tf24) == len(rt)) and all(
            a.code == b.code and a.entry_date == b.entry_date and (
                (str(a.exit_date) <= trunc_cut and a.exit_date == b.exit_date and abs(a.ret - b.ret) < 1e-12)
                or (str(a.exit_date) > trunc_cut and str(b.exit_reason) == "HOLDING_OPEN_EOD")
            ) for a, b in zip(tf24.itertuples(index=False), rt.itertuples(index=False))
        )

        if vid == "V0_BASE":
            base_tr, base_t1map = tr_df, t1map
            assert abs(row["FULL_30x"] - 828.79) < 0.02 and abs(row["VLT_30x"] - 6.81) < 0.02, row
            diffs = []
        else:
            diffs = rpit.diff_trades_full(vid, base_tr, tr_df)
            all_diffs.extend(diffs)

        p_dev = b1e.paired_top1_summary(base_t1map, t1map, c2.IS_LO, "2025-12-31")
        p_26 = b1e.paired_top1_summary(base_t1map, t1map, "2026-01-01", full_cut)
        p_vlt = b1e.paired_top1_summary(base_t1map, t1map, c2.VLT_LO, full_cut)
        row.update({
            "id": vid, "trunc_ok": bool(trunc_ok),
            "n_diff_all": len(diffs),
            "n_diff_vlt": sum(1 for d in diffs if d["entry_date"] >= c2.VLT_LO),
            "n_diff_2026": sum(1 for d in diffs if d["entry_date"] >= "2026-01-01"),
            "p_dev_chg": p_dev["n_chg"], "p_dev_bw": f"{p_dev['better']}/{p_dev['worse']}", "p_dev_pp": p_dev["d_mean_pp"],
            "p_vlt_chg": p_vlt["n_chg"], "p_vlt_bw": f"{p_vlt['better']}/{p_vlt['worse']}", "p_vlt_pp": p_vlt["d_mean_pp"],
            "p_26_chg": p_26["n_chg"], "p_26_bw": f"{p_26['better']}/{p_26['worse']}", "p_26_pp": p_26["d_mean_pp"],
        })
        rows.append(row)
        print(
            f"  {vid:28s} | DEV={row['DEV5Y_30x']:6.2f}x 26={row['OOS26_30x']:4.2f}x VLT={row['VLT_30x']:4.2f}x "
            f"FULL={row['FULL_30x']:6.2f}x(120={row['FULL_120x']:6.2f}x ex3={row['FULL_ex3x']:6.2f}x mdd={row['FULL_mdd']:5.1f}% cal={row['FULL_cal']:4.2f}) "
            f"| EW_DEV={row['EW_DEV5Y_30x']:5.2f}x EW_26={row['EW_OOS26_30x']:4.2f}x | dVLT={row['n_diff_vlt']} d26={row['n_diff_2026']} trunc={trunc_ok}"
        )

    pd.DataFrame(rows).to_csv(OUT_DIR / "layer2_l47_results.csv", index=False)
    diff_df = pd.DataFrame(all_diffs)
    diff_df.to_csv(OUT_DIR / "layer2_all_trade_diffs.csv", index=False)
    if not diff_df.empty:
        diff_df[diff_df["entry_date"] >= c2.VLT_LO].to_csv(OUT_DIR / "layer2_vlt_trade_diffs.csv", index=False)
        diff_df[diff_df["entry_date"] >= "2026-01-01"].to_csv(OUT_DIR / "layer2_oos26_trade_diffs.csv", index=False)
    print(f"Done Layer 2 in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
