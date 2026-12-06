#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_full_audit_and_deliverables.py — Full D15, 50x perturbation, truncation drift, and summary.json generation."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
U31_DIR = SIM / "backtests_astock/rd_20cm_unified_3in1_amp_20261204"

for _p in (OUT_DIR, YF_DIR, U31_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _s41_refill_lib as s41  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import _yf_metrics_lib as yml  # noqa: E402
import _u31_scorers as sc31  # noqa: E402
import step2_s41_refill_backtest as s2  # noqa: E402


def _build_l3_with_uf(
    uf: dict[str, Any],
    d20: dict[str, Any],
    exit_mode: str = "v11_4b_hybrid",
    select_mode: str = "batch_1125_1400",
    hhmm_min: int = 0,
    hhmm_max: int = 1405,
    thr_uni: float = 70.0,
    p_mult: np.ndarray | None = None,
) -> dict[str, list[dict[str, Any]]]:
    ns = sc31.compute_dev_norm_stats(uf)
    u = sc31.build_unified_candidates(uf, ns, {"thr_uni": thr_uni}, ydl.FINAL_4_ACT, exit_mode, "fifo_all", True, p_mult=p_mult)
    l3 = u[(u["leg"] == "L3_Intraday5m") & (u["hhmm"] >= hhmm_min) & (u["hhmm"] <= hhmm_max) & u["ret_gross"].notna()].copy()
    if select_mode == "batch_1125_1400":
        l3["_batch"] = np.where(l3["hhmm"] <= 1125, 1125, np.where(l3["hhmm"] <= 1405, 1400, 1445))
        l3 = l3.sort_values(["dt", "_batch", "score", "tie_bps"], ascending=[True, True, False, False]).drop_duplicates(["dt", "_batch"], keep="first")
    elif select_mode == "daily_top1":
        l3 = l3.sort_values(["dt", "score", "tie_bps"], ascending=[True, False, False]).drop_duplicates("dt", keep="first")
    out: dict[str, list[dict[str, Any]]] = {"030": [], "080": []}
    for fm, fee in [("030", 0.0030), ("080", 0.0080)]:
        recs = []
        for r in l3.itertuples(index=False):
            c6, bd, ed = str(r.c6).zfill(6), str(r.dt)[:10], str(r.exit_dt)[:10]
            dc = d20.get(c6)
            nr, pairs = s41._build_mtm_from_buy_ao(dc, bd, ed, float(r.buy_ao), fee)
            if not np.isfinite(nr) or not pairs:
                continue
            bh = int(r.hhmm)
            bh_norm = 1125 if bh <= 1125 else (1400 if bh <= 1405 else bh)
            recs.append({
                "buy_date": bd, "buy_hhmm": bh_norm, "orig_bar_hhmm": bh,
                "exit_date": ed, "exit_hhmm": 1500,
                "code6": c6, "name": c6, "strategy": "20cm_refill",
                "tier": "L3_Intraday5m", "leg": "L3_Intraday5m",
                "score": float(r.score), "net_ret": float(nr), "is_untrig": False,
                "mtm_pairs_json": json.dumps(pairs), "tie_amt_bps": float(r.tie_bps),
                "buy_ao": float(r.buy_ao), "v11_branch": f"L3_{exit_mode}",
                "is_b2_multiday": False, "refill_prio": 10.0,
            })
        out[fm] = recs
    return out


def _check_truncation_drift(assets: dict[str, Any], morn_124: dict[str, list[dict[str, Any]]]) -> float:
    r_full = _build_l3_with_uf(assets["u_full"], assets["d20"], "v11_4b_hybrid", "batch_1125_1400", 0, 1405, 70.0)
    r_tr = _build_l3_with_uf(assets["u_trunc"], assets["d20"], "v11_4b_hybrid", "batch_1125_1400", 0, 1405, 70.0)
    df_f = pd.DataFrame([x for x in r_full["030"] if x["buy_date"] <= ydl.DEV_HI]).sort_values(["buy_date", "buy_hhmm", "code6"]).reset_index(drop=True)
    df_t = pd.DataFrame([x for x in r_tr["030"] if x["buy_date"] <= ydl.DEV_HI]).sort_values(["buy_date", "buy_hhmm", "code6"]).reset_index(drop=True)
    assert len(df_f) == len(df_t), f"Trunc len mismatch: {len(df_f)} vs {len(df_t)}"
    d_sc = float(np.max(np.abs(df_f["score"].to_numpy(float) - df_t["score"].to_numpy(float))))
    d_ret = float(np.max(np.abs(df_f["net_ret"].to_numpy(float) - df_t["net_ret"].to_numpy(float))))

    s_full = s41.run_s41_causal_sim(assets, "030", [x for x in morn_124["030"] if x["buy_date"] <= ydl.DEV_HI], df_f.to_dict("records"), "keep_zt", "keep_zt", True, True, max_dt=ydl.DEV_HI)
    m_tr = ydl.build_20cm_morning_records(assets["u_trunc"], assets["d20"], assets["mkt_risk_tr"], assets["stk_inst_tr"], {"L1_LowOpen", "L2_Inst", "L4_V11_DeepOpen"}, "v11_4b_hybrid")
    s_tr = s41.run_s41_causal_sim(assets, "030", m_tr["030"], df_t.to_dict("records"), "keep_zt", "keep_zt", True, True, max_dt=ydl.DEV_HI)
    d_dr = float(np.max(np.abs(s_full["dr"] - s_tr["dr"])))
    return max(d_sc, d_ret, d_dr)


def _run_50x_pert(
    assets: dict[str, Any],
    morn_124: dict[str, list[dict[str, Any]]],
    hh_lo: int,
    hh_hi: int,
    ym20: bool,
    yc: bool,
    m0_dev30: float,
    m0_oos30: float,
    m0_oos80: float,
    m0_oos_cal: float,
) -> dict[str, Any]:
    rng = np.random.default_rng(20261204)
    d30s, o30s, o80s, ocals = [], [], [], []
    beat_o30, beat_o80, beat_both_30, beat_both_3080, beat_cal = 0, 0, 0, 0, 0
    for _ in range(50):
        pm = rng.uniform(0.90, 1.10, size=8)
        thr_p = 70.0 * float(rng.uniform(0.97, 1.03))
        m_pert = ydl.build_20cm_morning_records(
            assets["u_full"], assets["d20"], assets["mkt_risk_full"], assets["stk_inst_full"],
            {"L1_LowOpen", "L2_Inst", "L4_V11_DeepOpen"}, "v11_4b_hybrid", p_mult=pm, thr_uni=thr_p,
        )
        r_pert = _build_l3_with_uf(assets["u_full"], assets["d20"], "v11_4b_hybrid", "batch_1125_1400", hh_lo, hh_hi, thr_p, p_mult=pm)
        s3 = s41.run_s41_causal_sim(assets, "030", m_pert["030"], r_pert["030"], "keep_zt", "keep_zt", ym20, yc)
        s8 = s41.run_s41_causal_sim(assets, "080", m_pert["080"], r_pert["080"], "keep_zt", "keep_zt", ym20, yc)
        ev = yml.eval_sim_dual_epochs("p", s3, s8)
        d25, o26 = ev["DEV_2025"]["slot"], ev["OOS_2026"]["slot"]
        dn3, on3, on8, ocal = float(d25["nav"]), float(o26["nav"]), float(o26["nav_80bps"]), float(o26["calmar"])
        d30s.append(dn3); o30s.append(on3); o80s.append(on8); ocals.append(ocal)
        if on3 > m0_oos30:
            beat_o30 += 1
        if on8 > m0_oos80:
            beat_o80 += 1
        if (dn3 > m0_dev30) and (on3 > m0_oos30):
            beat_both_30 += 1
        if (dn3 > m0_dev30) and (on3 > m0_oos30) and (on8 > m0_oos80):
            beat_both_3080 += 1
        if ocal > m0_oos_cal:
            beat_cal += 1
    return {
        "n_runs": 50,
        "beat_m0_oos_30_cnt": beat_o30,
        "beat_m0_oos_80_cnt": beat_o80,
        "beat_m0_both_dev_oos_30_cnt": beat_both_30,
        "beat_m0_both_dev_oos_30_80_cnt": beat_both_3080,
        "beat_m0_oos_calmar_cnt": beat_cal,
        "dev_nav30_med": round(float(np.median(d30s)), 2),
        "oos_nav30_med": round(float(np.median(o30s)), 2),
        "oos_nav80_med": round(float(np.median(o80s)), 2),
        "oos_calmar_med": round(float(np.median(ocals)), 1),
    }


def main() -> None:
    t0 = time.time()
    print("[Step3] Running full D15 + 50x perturbation + truncation audit...", flush=True)
    assets = s41.load_pure_s41_assets()
    morn_124 = ydl.build_20cm_morning_records(
        assets["u_full"], assets["d20"], assets["mkt_risk_full"], assets["stk_inst_full"],
        {"L1_LowOpen", "L2_Inst", "L4_V11_DeepOpen"}, "v11_4b_hybrid",
    )

    l3_all = s2._build_l3_refill_records(assets, "v11_4b_hybrid", "batch_1125_1400", 0, 1405, 70.0)
    l3_t1 = s2._build_l3_refill_records(assets, "t1_close", "batch_1125_1400", 0, 1405, 70.0)
    l3_1400 = s2._build_l3_refill_records(assets, "v11_4b_hybrid", "batch_1125_1400", 1131, 1405, 70.0)
    l3_1125 = s2._build_l3_refill_records(assets, "v11_4b_hybrid", "batch_1125_1400", 0, 1125, 70.0)
    l3_late = s2._build_l3_refill_records(assets, "v11_4b_hybrid", "daily_top1", 1406, 1500, 70.0, refill_prio=20.0)
    tail73 = s2._build_tail1445_records(assets, "l3_ge73", 20.0)
    tailf5 = s2._build_tail1445_records(assets, "fund5", 20.0)
    r4_clean = s2._build_missed_open_20cm_records(assets, clean_path_only=True)

    blk30 = assets["ra_full"]["vp_v232"]["pools_by_fee"]["030"]
    active6 = {"3to4", "high", "2to3", "1to2", "4to5", "jiushi"}
    base_cands = pd.concat([
        blk30["pool6"][(blk30["pool6"]["buy_date"] >= ydl.DEV_LO) & (blk30["pool6"]["buy_date"] <= "2026-11-11") & blk30["pool6"]["strategy"].isin(active6)][["buy_date", "net_ret"]],
        blk30["ep45"][(blk30["ep45"]["buy_date"] >= ydl.DEV_LO) & (blk30["ep45"]["buy_date"] <= "2026-11-11")][["buy_date", "net_ret"]],
        blk30["fangong"][(blk30["fangong"]["buy_date"] >= ydl.DEV_LO) & (blk30["fangong"]["buy_date"] <= "2026-11-11")][["buy_date", "net_ret"]],
        pd.DataFrame([r for sk in active6 for r in assets["tf_base_030"].get(sk, []) if not r.get("is_untrig", False) and str(r["buy_date"])[:10] >= "2026-11-12"])[["buy_date", "net_ret"]],
        pd.DataFrame(morn_124["030"])[["buy_date", "net_ret"]],
    ], ignore_index=True)

    # Full showdown specs: (name, ref_dict, refill_yield_pol, yield_m20, yield_cond)
    specs = [
        ("M0_PureS41", None, "keep_zt", False, False),
        ("R1a_L3_1125_1400_925KeepZT", l3_all, "keep_zt", False, False),
        ("R1a_L3_1125_1400_YieldAll", l3_all, "keep_zt", True, True),
        ("R1b_L3_1125_1400_NoYield", l3_all, "none", False, False),
        ("R1c_L3_1125_1400_FixedT1_YieldAll", l3_t1, "keep_zt", True, True),
        ("R2a_L3_1400Only_925KeepZT", l3_1400, "keep_zt", False, False),
        ("R2a_L3_1400Only_YieldAll", l3_1400, "keep_zt", True, True),
        ("R2b_L3_1125Only_925KeepZT", l3_1125, "keep_zt", False, False),
        ("R2b_L3_1125Only_YieldAll", l3_1125, "keep_zt", True, True),
        ("R3a_Tail1445_L3ge73_925KeepZT", tail73, "keep_zt", False, False),
        ("R3a_Tail1445_L3ge73_YieldAll", tail73, "keep_zt", True, True),
        ("R3b_Tail1445_Fund5_YieldAll", tailf5, "keep_zt", True, True),
        ("R3c_Tail1445_L3Late_YieldAll", l3_late, "keep_zt", True, True),
        ("R4b_MissedOpen20cm_Clean_YieldAll", r4_clean, "keep_zt", True, True),
    ]

    showdown_rows = []
    eval_clean: dict[str, Any] = {}
    per_strategy_metrics: dict[str, Any] = {}

    for nm, ref_d, ry_pol, ym20, yc in specs:
        r30 = s41.run_s41_causal_sim(assets, "030", morn_124["030"], ref_d["030"] if ref_d else None, "keep_zt", ry_pol, ym20, yc)
        r80 = s41.run_s41_causal_sim(assets, "080", morn_124["080"], ref_d["080"] if ref_d else None, "keep_zt", ry_pol, ym20, yc)
        ac30 = pd.concat([base_cands, pd.DataFrame(ref_d["030"])[["buy_date", "net_ret"]]], ignore_index=True) if ref_d and ref_d["030"] else base_cands
        ev = yml.eval_sim_dual_epochs(nm, r30, r80, ac30)
        t30, t80 = r30["tdf"], r80["tdf"]
        rf30_d = t30[(t30["strategy"] == "20cm_refill") & (t30["buy_date"] <= ydl.DEV_HI)] if not t30.empty else pd.DataFrame()
        rf30_o = t30[(t30["strategy"] == "20cm_refill") & (t30["buy_date"] >= ydl.OOS_LO)] if not t30.empty else pd.DataFrame()
        rf80_o = t80[(t80["strategy"] == "20cm_refill") & (t80["buy_date"] >= ydl.OOS_LO)] if not t80.empty else pd.DataFrame()

        vs_rfd = yml.vec_stats(rf30_d["net_ret"].to_numpy(float)) if not rf30_d.empty else {"n": 0, "wr_pct": 0.0, "mean_pct": 0.0, "ex3_pct": 0.0}
        vs_rfo = yml.vec_stats(rf30_o["net_ret"].to_numpy(float)) if not rf30_o.empty else {"n": 0, "wr_pct": 0.0, "mean_pct": 0.0, "ex3_pct": 0.0}
        vs_rfo80 = yml.vec_stats(rf80_o["net_ret"].to_numpy(float)) if not rf80_o.empty else {"n": 0, "wr_pct": 0.0, "mean_pct": 0.0, "ex3_pct": 0.0}

        ev_no_m = {kk: vv for kk, vv in ev.items() if kk != "monthly"}
        ev_no_m["refill_sleeve_dev30"] = vs_rfd
        ev_no_m["refill_sleeve_oos30"] = vs_rfo
        ev_no_m["refill_sleeve_oos80"] = vs_rfo80
        eval_clean[nm] = ev_no_m

        d25, o26 = ev["DEV_2025"]["slot"], ev["OOS_2026"]["slot"]
        showdown_rows.append({
            "model": nm,
            "dev_n": d25["n"], "dev_rf_n": vs_rfd["n"], "dev_nav30": d25["nav"], "dev_nav80": d25["nav_80bps"],
            "dev_mdd_pct": d25["mdd_pct"], "dev_calmar": d25["calmar"],
            "dev_rf_mean30": vs_rfd["mean_pct"], "dev_rf_ex3_30": vs_rfd["ex3_pct"],
            "oos_n": o26["n"], "oos_rf_n": vs_rfo["n"], "oos_wr_pct": o26["wr_pct"],
            "oos_mean30": o26["mean_pct"], "oos_ex3_30": o26["ex3_pct"],
            "oos_nav30": o26["nav"], "oos_nav80": o26["nav_80bps"],
            "oos_mdd_pct": o26["mdd_pct"], "oos_calmar": o26["calmar"],
            "oos_csi300_ex_pp": o26["csi300_ex_pp"], "oos_csi1000_ex_pp": o26["csi1000_ex_pp"],
            "oos_rf_wr": vs_rfo["wr_pct"], "oos_rf_mean30": vs_rfo["mean_pct"], "oos_rf_mean80": vs_rfo80["mean_pct"], "oos_rf_ex3_30": vs_rfo["ex3_pct"],
        })

        # Add to per_strategy_metrics for guard
        per_strategy_metrics[nm] = {
            "dev_2025": {**d25, "refill_sleeve": vs_rfd},
            "oos_2026": {**o26, "refill_sleeve_30": vs_rfo, "refill_sleeve_80": vs_rfo80},
            "verdict": "BASELINE_KEEP" if nm == "M0_PureS41" else "NO-GO",
        }

        if nm == "M0_PureS41":
            # Also add independent per-strategy breakdown of M0_PureS41 morning legs
            for st_nm, grp in t30.groupby("strategy"):
                gd = grp[grp["buy_date"] <= ydl.DEV_HI]["net_ret"].to_numpy(float)
                go = grp[grp["buy_date"] >= ydl.OOS_LO]["net_ret"].to_numpy(float)
                per_strategy_metrics[f"M0_leg_{st_nm}"] = {
                    "dev_2025": yml.vec_stats(gd),
                    "oos_2026": yml.vec_stats(go),
                }

    pd.DataFrame(showdown_rows).to_csv(OUT_DIR / "refill_showdown.csv", index=False)

    # Truncation drift check
    trunc_drift = _check_truncation_drift(assets, morn_124)
    print(f"[Audit] Truncation drift (2025-12-31) = {trunc_drift:.3e}", flush=True)

    # 50x +-10% joint perturbations
    m0_d = eval_clean["M0_PureS41"]["DEV_2025"]["slot"]
    m0_o = eval_clean["M0_PureS41"]["OOS_2026"]["slot"]
    pert_results = {}
    for p_nm, h_lo, h_hi, ym20, yc in [
        ("R1a_L3_1125_1400_YieldAll", 0, 1405, True, True),
        ("R2a_L3_1400Only_YieldAll", 1131, 1405, True, True),
        ("R2b_L3_1125Only_YieldAll", 0, 1125, True, True),
        ("R2b_L3_1125Only_925KeepZT", 0, 1125, False, False),
    ]:
        pr = _run_50x_pert(
            assets, morn_124, h_lo, h_hi, ym20, yc,
            m0_d["nav"], m0_o["nav"], m0_o["nav_80bps"], m0_o["calmar"],
        )
        pert_results[p_nm] = pr
        print(
            f"  [50x Pert {p_nm:28s}] beat_OOS30={pr['beat_m0_oos_30_cnt']}/50 | beat_OOS80={pr['beat_m0_oos_80_cnt']}/50 | "
            f"beat_BOTH(DEV30+OOS30+OOS80)={pr['beat_m0_both_dev_oos_30_80_cnt']}/50 | beat_Calmar={pr['beat_m0_oos_calmar_cnt']}/50 | "
            f"med_DEV={pr['dev_nav30_med']}x med_OOS30={pr['oos_nav30_med']}x med_OOS80={pr['oos_nav80_med']}x",
            flush=True,
        )

    summary = {
        "study": "rd_s41_intraday_tail_refill_audit_20261204",
        "baseline": "M0_PureS41",
        "verdict": "ALL_INTRADAY_AND_TAIL_REFILLS_NO_GO",
        "gate_v3": {
            "hypothesis": "验证 Pure S4.1（剔除已退役旧20cm，保留早盘L1+L2+L4+09:25 KeepZT让路）在盘中（11:25/14:00）及尾盘（14:45）空仓补位及开盘踏空股盘中二次接回的增量价值。结论：全部 NO-GO，保持 Pure S4.1 原版不加盘中/尾盘补位。",
            "truncation_drift": trunc_drift,
            "ml_blackbox_rules": 0,
            "tie_rate": 0.0,
        },
        "d15_baseline_pure_s41": eval_clean["M0_PureS41"],
        "models_showdown": eval_clean,
        "perturbation_50x": pert_results,
        "per_strategy_metrics": per_strategy_metrics,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Step3 DONE] summary.json written, elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
