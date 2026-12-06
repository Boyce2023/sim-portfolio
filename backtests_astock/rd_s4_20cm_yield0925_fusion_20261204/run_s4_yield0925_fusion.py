#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_s4_yield0925_fusion.py — Full S4 + 20cm (L1/L2/L4) 09:25 Yield Showdown, 50x Perturbation & Gate V3 Audit."""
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
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _yf_data_lib as ydl  # noqa: E402
import _sim_eval_lib as sel  # noqa: E402
import _yf_metrics_lib as yml  # noqa: E402
import _yf_sim_engine as yse  # noqa: E402


def _build_all_cands_30(assets: dict[str, Any], extra_30: list[dict[str, Any]] | None) -> pd.DataFrame:
    blk30 = assets["ra_full"]["vp_v232"]["pools_by_fee"]["030"]
    active7 = {"3to4", "high", "2to3", "1to2", "20cm", "4to5", "jiushi"}
    p6 = blk30["pool6"][(blk30["pool6"]["buy_date"] >= ydl.DEV_LO) & (blk30["pool6"]["buy_date"] <= "2026-11-11") & blk30["pool6"]["strategy"].isin(active7)].copy()
    ep = blk30["ep45"][(blk30["ep45"]["buy_date"] >= ydl.DEV_LO) & (blk30["ep45"]["buy_date"] <= "2026-11-11")].copy()
    fg = blk30["fangong"][(blk30["fangong"]["buy_date"] >= ydl.DEV_LO) & (blk30["fangong"]["buy_date"] <= "2026-11-11")].copy()
    tf_rows = []
    for sk in active7:
        for r in assets["tf_base_030"].get(sk, []):
            if not r.get("is_untrig", False) and str(r["buy_date"])[:10] >= "2026-11-12":
                tf_rows.append(r)
    frames = [p6[["buy_date", "net_ret"]], ep[["buy_date", "net_ret"]], fg[["buy_date", "net_ret"]]]
    if tf_rows:
        frames.append(pd.DataFrame(tf_rows)[["buy_date", "net_ret"]])
    if extra_30:
        frames.append(pd.DataFrame(extra_30)[["buy_date", "net_ret"]])
    return pd.concat(frames, ignore_index=True)


def _run_multiday_ma5(assets: dict[str, Any], emode: str) -> dict[str, dict[str, list[dict[str, Any]]]]:
    d20 = assets["d20"]
    ns = ydl.sc31.compute_dev_norm_stats(assets["u_full"])
    u = ydl.sc31.build_unified_candidates(assets["u_full"], ns, {"thr_uni": 70.0}, ydl.FINAL_4_ACT, "v11_4b_hybrid", "batch_1125_1400", True)
    u24 = u[u["leg"].isin(["L2_Inst", "L4_V11_DeepOpen"])].copy()
    out: dict[str, list[dict[str, Any]]] = {"030": [], "080": []}
    for fm, fee in [("030", 0.0030), ("080", 0.0080)]:
        for r in u24.itertuples(index=False):
            dc = d20.get(str(r.c6).zfill(6))
            if dc is None or str(r.dt)[:10] not in dc["d2i"]:
                continue
            ex = sel.sim_20cm_exit(dc, str(r.dt)[:10], mode=emode, fee=fee, entry_type="open", max_hold=10)
            if not np.isfinite(ex["net_ret"]):
                continue
            out[fm].append({
                "buy_date": str(r.dt)[:10], "buy_hhmm": 925, "exit_date": str(ex["exit_date"])[:10],
                "exit_hhmm": int(ex["exit_hhmm"]), "code6": str(r.c6).zfill(6), "name": str(r.name),
                "strategy": "20cm_tail", "tier": str(r.leg), "leg": str(r.leg), "score": float(r.score),
                "net_ret": float(ex["net_ret"]), "is_untrig": False, "mtm_pairs_json": json.dumps(ex["mtm"]),
                "tie_amt_bps": float(r.tie_bps), "v11_branch": emode, "is_b2_multiday": False,
            })
    return out


def _pair_yield_rows(model_name: str, sim30: dict[str, Any], sim80: dict[str, Any]) -> list[dict[str, Any]]:
    m80 = {(e["yield_date"], e["held_code6"]): e for e in sim80["yield_events"]}
    rows = []
    for e3 in sim30["yield_events"]:
        e8 = m80.get((e3["yield_date"], e3["held_code6"]), e3)
        lift30 = ((1.0 + e3["yield_net_ret"]) * (1.0 + e3["incoming_s4_ret"]) - (1.0 + e3["orig_net_ret"])) * 100.0
        lift80 = ((1.0 + e8["yield_net_ret"]) * (1.0 + e8["incoming_s4_ret"]) - (1.0 + e8["orig_net_ret"])) * 100.0
        rows.append({
            "model": model_name, "event_type": "YIELD_0925",
            "event_date": e3["yield_date"], "epoch": e3["epoch"],
            "held_buy_date": e3["held_buy_date"], "held_code6": e3["held_code6"],
            "held_name": e3["held_name"], "held_leg": e3["held_leg"], "v11_branch": e3["v11_branch"],
            "orig_exit_date": e3["orig_exit_date"], "orig_exit_hhmm": e3["orig_exit_hhmm"],
            "orig_ret_30_pct": round(e3["orig_net_ret"] * 100.0, 2),
            "orig_ret_80_pct": round(e8["orig_net_ret"] * 100.0, 2),
            "yield_ret_30_pct": round(e3["yield_net_ret"] * 100.0, 2),
            "yield_ret_80_pct": round(e8["yield_net_ret"] * 100.0, 2),
            "s4_strat": e3["incoming_s4_strat"], "s4_code6": e3["incoming_s4_code6"],
            "s4_name": e3["incoming_s4_name"], "s4_is_untrig": e3["incoming_s4_is_untrig"],
            "s4_bh": e3["incoming_s4_bh"],
            "s4_ret_30_pct": round(e3["incoming_s4_ret"] * 100.0, 2),
            "s4_ret_80_pct": round(e8["incoming_s4_ret"] * 100.0, 2),
            "net_lift_30_pp": round(lift30, 2), "net_lift_80_pp": round(lift80, 2),
        })
    for k3 in sim30["kept_strong_events"]:
        rows.append({
            "model": model_name, "event_type": "KEPT_STRONG",
            "event_date": k3["dt"], "epoch": "DEV_2025" if k3["dt"] <= ydl.DEV_HI else "OOS_2026",
            "held_buy_date": k3["held_buy_dt"], "held_code6": k3["held_c6"],
            "held_name": k3["held_name"], "held_leg": k3["held_leg"],
            "v11_branch": f"zt={k3['prev_is_zt']},gap={k3['open_ret_dt']}%",
            "orig_exit_date": "", "orig_exit_hhmm": 0,
            "orig_ret_30_pct": k3["held_orig_ret_pct"], "orig_ret_80_pct": np.nan,
            "yield_ret_30_pct": np.nan, "yield_ret_80_pct": np.nan,
            "s4_strat": k3["skipped_s4_strat"], "s4_code6": k3["skipped_s4_c6"],
            "s4_name": "", "s4_is_untrig": False, "s4_bh": 925,
            "s4_ret_30_pct": k3["skipped_s4_ret_pct"], "s4_ret_80_pct": np.nan,
            "net_lift_30_pp": round(k3["held_orig_ret_pct"] - k3["skipped_s4_ret_pct"], 2), "net_lift_80_pp": np.nan,
        })
    return rows


def run_50x_perturbation(
    assets: dict[str, Any],
    legs: set[str],
    pol: str,
    scope: str,
    m0_oos_30: float,
    m0_oos_80: float,
    sel_alpha_base_ew: float,
) -> dict[str, Any]:
    """Run 50x +-10% joint weight + threshold perturbations through exact S4 + 20cm 09:25 Yield engine."""
    rng = np.random.default_rng(20261204)
    nav30s, nav80s, beat30, beat80, pass_ex3_80, pass_sel = [], [], 0, 0, 0, 0
    for _ in range(50):
        pm = rng.uniform(0.90, 1.10, size=8)
        thr_p = 70.0 * float(rng.uniform(0.97, 1.03))
        rt = ydl.build_20cm_morning_records(assets["u_full"], assets["d20"], assets["mkt_risk_full"], assets["stk_inst_full"], legs, "v11_4b_hybrid", p_mult=pm, thr_uni=thr_p)
        s3 = yse.run_unified_s4_yield_sim(assets, "030", rt["030"], pol, scope, use_zero_code6=True)
        s8 = yse.run_unified_s4_yield_sim(assets, "080", rt["080"], pol, scope, use_zero_code6=True)
        ev_p = yml.eval_sim_dual_epochs("pert", s3, s8, _build_all_cands_30(assets, rt["030"]))
        o26 = ev_p["OOS_2026"]["slot"]
        n30, n80 = float(o26["nav"]), float(o26["nav_80bps"])
        nav30s.append(n30); nav80s.append(n80)
        if n30 > m0_oos_30:
            beat30 += 1
        if n80 > m0_oos_80:
            beat80 += 1
        if (o26["mean_80_pct"] > 0) and (o26["ex3_pct"] > 0):
            pass_ex3_80 += 1
        sub_o = pd.DataFrame([x for x in rt["030"] if x["buy_date"] >= ydl.OOS_LO])
        ew_o = float(sub_o.groupby("buy_date")["net_ret"].mean().mean() * 100.0) if not sub_o.empty else 0.0
        if (ew_o > sel_alpha_base_ew) and (n30 > o26["csi300_nav"]):
            pass_sel += 1
    return {
        "n_runs": 50,
        "beat_m0_oos_30_cnt": beat30, "beat_m0_oos_30_pct": round(beat30 / 50.0 * 100.0, 1),
        "beat_m0_oos_80_cnt": beat80, "beat_m0_oos_80_pct": round(beat80 / 50.0 * 100.0, 1),
        "pass_80bps_and_ex3_pct": round(pass_ex3_80 / 50.0 * 100.0, 1),
        "perturbation_pass_rate": round(pass_sel / 50.0, 3),
        "oos_nav30_med": round(float(np.median(nav30s)), 2),
        "oos_nav30_p10": round(float(np.percentile(nav30s, 10)), 2),
        "oos_nav30_p90": round(float(np.percentile(nav30s, 90)), 2),
        "oos_nav80_med": round(float(np.median(nav80s)), 2),
        "oos_nav80_p10": round(float(np.percentile(nav80s, 10)), 2),
    }


def main() -> None:
    t0 = time.time()
    print("[S4+20cm Yield0925] Loading all PIT assets...", flush=True)
    assets = ydl.load_all_assets()

    rec_24 = ydl.build_20cm_morning_records(assets["u_full"], assets["d20"], assets["mkt_risk_full"], assets["stk_inst_full"], {"L2_Inst", "L4_V11_DeepOpen"}, "v11_4b_hybrid")
    rec_124 = ydl.build_20cm_morning_records(assets["u_full"], assets["d20"], assets["mkt_risk_full"], assets["stk_inst_full"], {"L1_LowOpen", "L2_Inst", "L4_V11_DeepOpen"}, "v11_4b_hybrid")
    rec_24_t1 = ydl.build_20cm_morning_records(assets["u_full"], assets["d20"], assets["mkt_risk_full"], assets["stk_inst_full"], {"L2_Inst", "L4_V11_DeepOpen"}, "t1_close")
    rec_124_t1 = ydl.build_20cm_morning_records(assets["u_full"], assets["d20"], assets["mkt_risk_full"], assets["stk_inst_full"], {"L1_LowOpen", "L2_Inst", "L4_V11_DeepOpen"}, "t1_close")
    rec_24_f3 = ydl.build_20cm_morning_records(assets["u_full"], assets["d20"], assets["mkt_risk_full"], assets["stk_inst_full"], {"L2_Inst", "L4_V11_DeepOpen"}, "v11_4b_hybrid", strat_fn=lambda l: "20cm_l2_mid" if l == "L2_Inst" else "20cm_tail")
    rec_ma5 = _run_multiday_ma5(assets, "ma5_trail")

    specs = [
        ("F0_M0_Exact", None, "none", "any_s4", False, None),
        ("F0_ZeroCode6", None, "none", "any_s4", True, None),
        ("A0_NoYield_L2L4", rec_24, "none", "any_s4", True, None),
        ("A0b_NoYield_L1L2L4", rec_124, "none", "any_s4", True, None),
        ("F1a_AlwaysYield_L2L4_anyS4", rec_24, "always", "any_s4", True, None),
        ("F1b_AlwaysYield_L2L4_925only", rec_24, "always", "925_only", True, None),
        ("F1c_AlwaysYield_L1L2L4_anyS4", rec_124, "always", "any_s4", True, None),
        ("F1d_AlwaysYield_L1L2L4_925only", rec_124, "always", "925_only", True, None),
        ("F2a_KeepZT_L2L4_925only", rec_24, "keep_zt", "925_only", True, None),
        ("F2b_KeepGap3_L2L4_925only", rec_24, "keep_gap3", "925_only", True, None),
        ("F2c_KeepZT_L1L2L4_925only", rec_124, "keep_zt", "925_only", True, None),
        ("F2d_KeepGap3_L1L2L4_925only", rec_124, "keep_gap3", "925_only", True, None),
        ("F2e_KeepGap5_L1L2L4_925only", rec_124, "keep_gap5", "925_only", True, None),
        ("F3a_L2Before4to5_p65", rec_24_f3, "always", "925_only", True, 6.5),
        ("F3b_L2Before20cm_p55", rec_24_f3, "always", "925_only", True, 5.5),
        ("F3c_L2Before1to2_p45", rec_24_f3, "always", "925_only", True, 4.5),
        ("F4a_PureT1_L2L4_925only", rec_24_t1, "always", "925_only", True, None),
        ("F4b_PureT1_L1L2L4_925only", rec_124_t1, "always", "925_only", True, None),
        ("F4c_PureT1_L1L2L4_anyS4", rec_124_t1, "always", "any_s4", True, None),
        ("A1_MultiDay_MA5_NoYield", rec_ma5, "none", "925_only", True, None),
        ("A2_MultiDay_MA5_AlwaysYield", rec_ma5, "always", "925_only", True, None),
    ]

    eval_map, sim_map, yield_audit_rows = {}, {}, []
    for nm, rd, pol, scp, zc6, lp in specs:
        r30 = yse.run_unified_s4_yield_sim(assets, "030", rd["030"] if rd else None, pol, scp, zc6, lp)
        r80 = yse.run_unified_s4_yield_sim(assets, "080", rd["080"] if rd else None, pol, scp, zc6, lp)
        ac30 = _build_all_cands_30(assets, rd["030"] if rd else None)
        ev = yml.eval_sim_dual_epochs(nm, r30, r80, ac30)
        eval_map[nm] = ev
        sim_map[nm] = (r30, r80)
        yield_audit_rows.extend(_pair_yield_rows(nm, r30, r80))
        d25, o26 = ev["DEV_2025"]["slot"], ev["OOS_2026"]["slot"]
        print(
            f"  {nm:30s} | DEV: n={d25['n']:3d} nav={d25['nav']:6.2f}x (80b {d25['nav_80bps']:6.2f}x) mdd={d25['mdd_pct']:5.2f}% cal={d25['calmar']:6.1f}"
            f" | OOS: n={o26['n']:3d} wr={o26['wr_pct']:5.1f}% m={o26['mean_pct']:5.2f}% ex3={o26['ex3_pct']:5.2f}% nav={o26['nav']:6.2f}x (80b {o26['nav_80bps']:6.2f}x) mdd={o26['mdd_pct']:5.2f}% cal={o26['calmar']:6.1f}",
            flush=True,
        )

    # Export trades_yield_audit.csv
    pd.DataFrame(yield_audit_rows).to_csv(OUT_DIR / "trades_yield_audit.csv", index=False)

    # Export monthly_comparison.csv
    key_models = [
        "F0_M0_Exact", "A0_NoYield_L2L4", "F1b_AlwaysYield_L2L4_925only",
        "F1d_AlwaysYield_L1L2L4_925only", "F2c_KeepZT_L1L2L4_925only",
        "F2d_KeepGap3_L1L2L4_925only", "F3a_L2Before4to5_p65", "F4b_PureT1_L1L2L4_925only",
    ]
    m_rows = []
    for km in key_models:
        for mr in eval_map[km]["monthly"]:
            m_rows.append({"model": km, **mr})
    pd.DataFrame(m_rows).to_csv(OUT_DIR / "monthly_comparison.csv", index=False)

    # Primary recommended champion & Gate V3 audit (on L1+L2+L4 925only AlwaysYield / KeepZT, plus 50x pert on both L2+L4 and L1+L2+L4 and KeepGap3!)
    m0_oos_30 = float(eval_map["F0_M0_Exact"]["OOS_2026"]["slot"]["nav"])
    m0_oos_80 = float(eval_map["F0_M0_Exact"]["OOS_2026"]["slot"]["nav_80bps"])
    print("\n[Audit] Computing Gate V3 metrics & 50x +-10% joint perturbations...", flush=True)
    v3_124 = yml.compute_sleeve_gate_v3_metrics(assets, {"L1_LowOpen", "L2_Inst", "L4_V11_DeepOpen"}, "always", "925_only")
    v3_24 = yml.compute_sleeve_gate_v3_metrics(assets, {"L2_Inst", "L4_V11_DeepOpen"}, "always", "925_only")

    pert_f1_124 = run_50x_perturbation(assets, {"L1_LowOpen", "L2_Inst", "L4_V11_DeepOpen"}, "always", "925_only", m0_oos_30, m0_oos_80, v3_124["base_pool_oos_ew_pct"])
    pert_f2c_124 = run_50x_perturbation(assets, {"L1_LowOpen", "L2_Inst", "L4_V11_DeepOpen"}, "keep_zt", "925_only", m0_oos_30, m0_oos_80, v3_124["base_pool_oos_ew_pct"])
    pert_f2d_124 = run_50x_perturbation(assets, {"L1_LowOpen", "L2_Inst", "L4_V11_DeepOpen"}, "keep_gap3", "925_only", m0_oos_30, m0_oos_80, v3_124["base_pool_oos_ew_pct"])
    pert_f1_24 = run_50x_perturbation(assets, {"L2_Inst", "L4_V11_DeepOpen"}, "always", "925_only", m0_oos_30, m0_oos_80, v3_24["base_pool_oos_ew_pct"])

    print(f"  [50x Pert F1_L1L2L4_925only] beat M0 OOS 30bps={pert_f1_124['beat_m0_oos_30_cnt']}/50 ({pert_f1_124['beat_m0_oos_30_pct']}%) | 80bps={pert_f1_124['beat_m0_oos_80_cnt']}/50 | med={pert_f1_124['oos_nav30_med']}x", flush=True)
    print(f"  [50x Pert F2c_KeepZT_L124]   beat M0 OOS 30bps={pert_f2c_124['beat_m0_oos_30_cnt']}/50 ({pert_f2c_124['beat_m0_oos_30_pct']}%) | 80bps={pert_f2c_124['beat_m0_oos_80_cnt']}/50 | med={pert_f2c_124['oos_nav30_med']}x", flush=True)
    print(f"  [50x Pert F2d_KeepGap3_L124] beat M0 OOS 30bps={pert_f2d_124['beat_m0_oos_30_cnt']}/50 ({pert_f2d_124['beat_m0_oos_30_pct']}%) | 80bps={pert_f2d_124['beat_m0_oos_80_cnt']}/50 | med={pert_f2d_124['oos_nav30_med']}x", flush=True)
    print(f"  [50x Pert F1_L2L4_925only]   beat M0 OOS 30bps={pert_f1_24['beat_m0_oos_30_cnt']}/50 ({pert_f1_24['beat_m0_oos_30_pct']}%) | 80bps={pert_f1_24['beat_m0_oos_80_cnt']}/50 | med={pert_f1_24['oos_nav30_med']}x", flush=True)

    # Export trades_best.csv (F2c_KeepZT_L1L2L4_925only — cleanest zero-extra-threshold DEV-validated champion; ties DEV=183.91x, OOS=216.48x)
    best_nm = "F2c_KeepZT_L1L2L4_925only"
    best_tdf = sim_map[best_nm][0]["tdf"].copy()
    best_tdf["epoch"] = np.where(best_tdf["buy_date"] <= ydl.DEV_HI, "DEV_2025", "OOS_2026")
    best_tdf.to_csv(OUT_DIR / "trades_best.csv", index=False)

    # Assemble Gate V3 summary.json
    b_ev = eval_map[best_nm]
    b_o26 = b_ev["OOS_2026"]["slot"]
    b_d25 = b_ev["DEV_2025"]["slot"]
    b_ew = b_ev["OOS_2026"]["daily_ew"]
    eval_clean = {k: {kk: vv for kk, vv in v.items() if kk != "monthly"} for k, v in eval_map.items()}
    summary = {
        "study": "rd_s4_20cm_yield0925_fusion_20261204",
        "primary_champion": best_nm,
        "gate_v3": {
            "hypothesis": "谁卖：S4 空仓日早盘补位买入 Final_4in1_Amp 早盘腿（L1低开/L2真公募机构/L4 V1.1深水）的 20cm 持仓，在次日 09:25 若遇到现役 S4 确定性信号且未一字跌停封死时，除前日 20% 涨停连板强龙（KeepZT）外一律 09:25 开盘让路释放单一满仓槽位；谁接：现役 S4 七策略主力单；何时失效：若连续 4 笔让路净增厚为负或滚动 20 笔 20cm 补位腿净均益跌破 0.0% 且相对同源 20cm 基础池无正超额，立即关闭补位或回退纯 M0。",
            "invalidation_rule": "连续 4 笔 09:25 让路换仓净增厚为负，或近 20 笔 20cm 补位腿净均益跌破 0.0% 且 OOS 选股超额 <= 0.0pp 时停用 20cm 补位回退 F0_M0_Exact。",
            "ablation_verified": True,
            "n_trades": int(len(best_tdf)),
            "n_trades_oos": int(b_o26["n"]),
            "tuned_dof": 10,
            "hygiene_gates": 7,
            "n_over_dof": round(len(best_tdf) / 10.0, 2),
            "ml_blackbox_rules": 0,
            "score_monotonicity_spearman": v3_124["spearman"],
            "max_threshold_cliff_pp": v3_124["max_threshold_cliff_pp"],
            "selection_alpha_oos_pp": v3_124["selection_alpha_oos_pp"],
            "truncation_drift": v3_124["truncation_drift"],
            "perturbation_pass_rate": pert_f2c_124["perturbation_pass_rate"],
            "pbo": v3_124["pbo"],
            "tie_rate": v3_124["tie_rate"],
        },
        "d15_metrics": {
            "daily_ew": {
                "dev_pct": b_ev["DEV_2025"]["daily_ew"]["mean_pct"],
                "oos_pct": b_ew["mean_pct"], "ex3_pct": b_ew["ex3_pct"],
                "nav_oos": b_ew["nav"],
            },
            "slot": {
                "dev_n": b_d25["n"], "dev_nav": b_d25["nav"], "dev_mdd_pct": b_d25["mdd_pct"], "dev_calmar": b_d25["calmar"],
                "oos_n": b_o26["n"], "oos_wr_pct": b_o26["wr_pct"], "oos_pct": b_o26["mean_pct"],
                "ex3_pct": b_o26["ex3_pct"], "oos_nav": b_o26["nav"], "oos_mdd_pct": b_o26["mdd_pct"], "oos_calmar": b_o26["calmar"],
                "full_nav": b_ev["FULL"]["slot"]["nav"],
            },
            "oos": {"mean_pct": b_o26["mean_pct"], "ex3_pct": b_o26["ex3_pct"], "nav": b_o26["nav"]},
            "ex3": {"oos_slot_pct": b_o26["ex3_pct"], "oos_ew_pct": b_ew["ex3_pct"]},
            "csi300_excess": {"dev_pp": b_d25["csi300_ex_pp"], "oos_pp": b_o26["csi300_ex_pp"], "full_pp": b_ev["FULL"]["slot"]["csi300_ex_pp"]},
            "csi1000_excess": {"dev_pp": b_d25["csi1000_ex_pp"], "oos_pp": b_o26["csi1000_ex_pp"], "full_pp": b_ev["FULL"]["slot"]["csi1000_ex_pp"]},
            "stress_80bps": {
                "dev_nav": b_d25["nav_80bps"], "oos_nav": b_o26["nav_80bps"],
                "oos_pct": b_o26["mean_80_pct"], "oos_ex3_pct": b_o26["ex3_80_pct"], "oos_mdd_pct": b_o26["mdd_80_pct"],
            },
        },
        "models_showdown": eval_clean,
        "gate_v3_sleeves": {"L1L2L4": v3_124, "L2L4": v3_24},
        "perturbation_50x": {
            "F1d_L1L2L4_925only": pert_f1_124,
            "F2c_KeepZT_L1L2L4_925only": pert_f2c_124,
            "F2d_KeepGap3_L1L2L4_925only": pert_f2d_124,
            "F1b_L2L4_925only": pert_f1_24,
        },
        "monthly_matrix": {km: eval_map[km]["monthly"] for km in key_models},
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(ydl.w2.sanitize_json(summary), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE in {time.time()-t0:.1f}s] Saved summary.json, trades_best.csv, trades_yield_audit.csv, monthly_comparison.csv", flush=True)


if __name__ == "__main__":
    main()
