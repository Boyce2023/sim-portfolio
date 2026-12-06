#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_s4_tail_and_deliverables.py — S4 50/50 & 70/30 combo, S4 tail-insertion (L2+L4 + 09:25 yield) & deliverables."""
from __future__ import annotations

import json
import pickle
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
BASE_DIR = SIM / "backtests_astock/rd_20cm_unified_3in1_amp_20261204"
S4_W2_DIR = SIM / "backtests_astock/rd_s4_zsxq_merged_wave2_20261204"
for _p in (str(OUT_DIR), str(BASE_DIR), str(S4_W2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _u31_data_lib as pdl  # noqa: E402
import _u31_scorers_v2 as sc2  # noqa: E402
import _u31_sim_lib as sl  # noqa: E402
import _v2_pit_lib as v2p  # noqa: E402
import _w2_data_lib as w2  # noqa: E402
import step2_s4_wave2_backtest as s4w2  # noqa: E402
import step4_merged_portfolio_comparison as s4m  # noqa: E402
from step2_unified_ablation_and_matrix import eval_s4_combo  # noqa: E402
from step3_full_audit_and_deliverables import _compute_monthly_and_weekly  # noqa: E402


def _uni_l2_l4_to_tail_pool(
    uni_df: pd.DataFrame,
    adjc: dict[tuple[str, str], float],
    all_dts: list[str],
) -> tuple[dict[str, pd.DataFrame], dict[str, list[dict[str, Any]]]]:
    """Convert L2+L4 rows into S4 20cm_tail pool (30bps & 80bps) with multiplicative MTM pairs."""
    sub = uni_df[uni_df["leg"].isin(["L2_Inst", "L4_V11_DeepOpen"])].copy()
    d2i = {d: i for i, d in enumerate(all_dts)}
    out_pre: dict[str, pd.DataFrame] = {}
    out_tf: dict[str, list[dict[str, Any]]] = {"030": [], "080": []}
    for fm, fee in [("030", 0.0030), ("080", 0.0080)]:
        recs_pre = []
        for r in sub.itertuples(index=False):
            bd = str(r.dt)[:10]
            ed = str(r.exit_dt)[:10]
            if bd not in d2i or ed not in d2i or not np.isfinite(r.ret_gross):
                continue
            i0, i1 = d2i[bd], d2i[ed]
            net_r = (1.0 + float(r.ret_gross)) * (1.0 - fee) - 1.0
            pairs: list[list[Any]] = []
            if i0 == i1:
                pairs.append([ed, float(1.0 + net_r)])
            else:
                prev_px = float(r.buy_ao) if (np.isfinite(r.buy_ao) and r.buy_ao > 0) else adjc.get((r.c6, bd), 1.0)
                cum = 1.0
                for idx in range(i0, i1):
                    dt_k = all_dts[idx]
                    cur_px = adjc.get((r.c6, dt_k), prev_px)
                    m_k = (cur_px / prev_px) if prev_px > 0 else 1.0
                    pairs.append([dt_k, float(m_k)])
                    cum *= m_k
                    prev_px = cur_px
                pairs.append([ed, float((1.0 + net_r) / max(cum, 1e-8))])
            rec = {
                "buy_date": bd, "buy_hhmm": 925, "exit_date": ed, "exit_hhmm": 1500,
                "code6": str(r.c6).zfill(6), "name": str(r.name),
                "strategy": "20cm_tail", "tier": "20cm_tail",
                "score": float(r.score), "net_ret": float(net_r), "is_untrig": False,
                "mtm_pairs_json": json.dumps(pairs), "tie_amt_bps": float(r.tie_bps),
                "legs_json": json.dumps([{"code6": str(r.c6).zfill(6), "buy_date": bd, "exit_date": ed, "exit_hhmm": 1500}]),
            }
            if bd <= "2026-11-11":
                recs_pre.append(rec)
            if bd >= "2026-11-12":
                out_tf[fm].append({**rec, "is_open_mtm": (ed == "2026-12-03")})
        out_pre[fm] = pd.DataFrame(recs_pre) if recs_pre else pd.DataFrame()
    return out_pre, out_tf


def _sim_tail_with_0925_yield(
    m0_tdf: pd.DataFrame,
    m0_dr: np.ndarray,
    cal_arr: list[str],
    uni_df: pd.DataFrame,
    adjc: dict[tuple[str, str], float],
    adjo: dict[tuple[str, str], float],
    fee_bps: float = 30.0,
) -> dict[str, Any]:
    """Simulate S4 + L2/L4 Tail (idle-slot fill, strictly yields at T+1 09:25 if S4 triggers -> 0 S4 crowding)."""
    d2i = {d: i for i, d in enumerate(cal_arr)}
    T = len(cal_arr)
    s4_days = {str(r.buy_date)[:10]: str(r.exit_date)[:10] for r in m0_tdf.itertuples(index=False)}
    # Build busy mask of M0 S4 (strictly zero crowding out of M0)
    m0_busy = np.zeros(T, dtype=bool)
    for r in m0_tdf.itertuples(index=False):
        i0, i1 = d2i.get(str(r.buy_date)[:10]), d2i.get(str(r.exit_date)[:10])
        if i0 is not None and i1 is not None:
            m0_busy[i0 : i1 + 1] = True

    l24 = uni_df[uni_df["leg"].isin(["L2_Inst", "L4_V11_DeepOpen"])].copy()
    l24 = l24.sort_values(["dt", "score", "tie_bps"], ascending=[True, False, False], kind="mergesort").drop_duplicates("dt", keep="first")
    fee_m = 1.0 - fee_bps / 10000.0
    dr = np.asarray(m0_dr, dtype=np.float64).copy()
    tail_busy_until = -1
    fills = []
    yields = 0

    for r in l24.itertuples(index=False):
        bd = str(r.dt)[:10]
        ed = str(r.exit_dt)[:10]
        i0, i1 = d2i.get(bd), d2i.get(ed)
        if i0 is None or i1 is None or not np.isfinite(r.ret_gross):
            continue
        if m0_busy[i0] or i0 <= tail_busy_until:
            continue
        # Check if S4 enters during (i0, i1] -> yield at first S4 entry day k 09:25 open
        yield_i = None
        for k in range(i0 + 1, min(i1 + 1, T)):
            if m0_busy[k]:
                yield_i = k
                break
        if yield_i is not None:
            yields += 1
            sell_px = adjo.get((r.c6, cal_arr[yield_i]), adjc.get((r.c6, cal_arr[yield_i - 1]), 0.0))
            buy_px = float(r.buy_ao) if (np.isfinite(r.buy_ao) and r.buy_ao > 0) else adjc.get((r.c6, bd), 1.0)
            net_r = (sell_px / buy_px) * fee_m - 1.0 if (buy_px > 0 and sell_px > 0) else 0.0
            end_i = yield_i
            prev_px = buy_px
            cum = 1.0
            for idx in range(i0, end_i):
                cur_px = adjc.get((r.c6, cal_arr[idx]), prev_px)
                seg_r = (cur_px / prev_px - 1.0) if prev_px > 0 else 0.0
                dr[idx] = seg_r
                cum *= (1.0 + seg_r)
                prev_px = cur_px
            # On yield_i, S4 enters at 09:25 and earns m0_dr[yield_i]; combine yield leg + S4 day return
            y_seg = (1.0 + net_r) / max(cum, 1e-8) - 1.0
            dr[yield_i] = (1.0 + y_seg) * (1.0 + dr[yield_i]) - 1.0
            tail_busy_until = yield_i - 1
        else:
            net_r = (1.0 + float(r.ret_gross)) * fee_m - 1.0
            prev_px = float(r.buy_ao) if (np.isfinite(r.buy_ao) and r.buy_ao > 0) else adjc.get((r.c6, bd), 1.0)
            cum = 1.0
            for idx in range(i0, i1):
                cur_px = adjc.get((r.c6, cal_arr[idx]), prev_px)
                seg_r = (cur_px / prev_px - 1.0) if prev_px > 0 else 0.0
                dr[idx] = seg_r
                cum *= (1.0 + seg_r)
                prev_px = cur_px
            dr[i1] = (1.0 + net_r) / max(cum, 1e-8) - 1.0
            tail_busy_until = i1
        fills.append({"dt": bd, "c6": r.c6, "leg": r.leg, "net_ret": float(net_r), "yielded": yield_i is not None})

    res = {}
    for ep, lo, hi in [("DEV", pdl.DEV_LO, pdl.DEV_HI), ("OOS", pdl.OOS_LO, pdl.OOS_HI), ("FULL", pdl.DEV_LO, pdl.OOS_HI)]:
        mk = np.array([lo <= x <= hi for x in cal_arr], dtype=bool)
        sub_dr = dr[mk]
        nav_c = np.cumprod(1.0 + sub_dr)
        seq = np.concatenate([[1.0], nav_c])
        mdd = float(-np.min(seq / np.maximum.accumulate(seq) - 1.0) * 100.0)
        nav = float(nav_c[-1])
        cagr = (nav ** (242.0 / max(1, len(sub_dr))) - 1.0) * 100.0
        n_f = sum(1 for x in fills if lo <= x["dt"] <= hi)
        res[ep] = {"nav": round(nav, 4), "mdd_pct": round(mdd, 2), "calmar": round(cagr / max(mdd, 1e-4), 2), "tail_fills": n_f}
    res["yield_cnt"] = yields
    return res


def run_s4_tail_comparison(
    uni_base: pd.DataFrame,
    uni_v2: pd.DataFrame,
    adjc: dict[tuple[str, str], float],
    adjo: dict[tuple[str, str], float],
    all_dts: list[str],
) -> dict[str, Any]:
    with open(w2.CACHE_DIR / "w2_prepared_data.pkl", "rb") as f:
        prep = pickle.load(f)
    with open(w2.REBUILD_FULL_PKL, "rb") as f:
        ra_full = pickle.load(f)
    with open(w2.TRIB_PRE_PKL, "rb") as f:
        P = pickle.load(f)
    audit_tf = json.loads(w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
    tf_base_030 = s4m.build_tf_base_records(P["tf_data_full"], audit_tf, fee_rt=0.0030)
    tf_base_080 = s4m.build_tf_base_records(P["tf_data_full"], audit_tf, fee_rt=0.0080)
    bps_lu = s4w2.build_bps_lookup(ra_full, prep["cand_20cm"], prep["raw_1to2"], prep["raw_2to3"])

    m0_sp = s4w2.run_s4_merged_sim("M0_S4_ZeroCode6", ra_full, P, tf_base_030, tf_base_080, bps_lu, use_zero_code6=True)
    m0_ev = s4w2.eval_s4_dual_epochs(m0_sp)

    tail_base = _uni_l2_l4_to_tail_pool(uni_base, adjc, all_dts)
    tail_v2 = _uni_l2_l4_to_tail_pool(uni_v2, adjc, all_dts)
    sp_base = s4w2.run_s4_merged_sim("S4_plus_Base4in1_L2L4_Tail", ra_full, P, tf_base_030, tf_base_080, bps_lu, tail_pools={"20cm_tail": tail_base}, use_zero_code6=True)
    sp_v2 = s4w2.run_s4_merged_sim("S4_plus_V2Final_L2L4_Tail", ra_full, P, tf_base_030, tf_base_080, bps_lu, tail_pools={"20cm_tail": tail_v2}, use_zero_code6=True)

    out: dict[str, Any] = {"native_tailfill": {}, "strict_0925_yield": {}}
    for lbl, sp in [("M0_S4_ZeroCode6", m0_sp), ("S4_plus_Base4in1_L2L4_Tail", sp_base), ("S4_plus_V2Final_L2L4_Tail", sp_v2)]:
        ev = m0_ev if lbl == "M0_S4_ZeroCode6" else s4w2.eval_s4_dual_epochs(sp, m0_sp)
        out["native_tailfill"][lbl] = {
            "DEV": ev["DEV_2025"]["slot"], "OOS": ev["OOS_2026"]["slot"], "FULL": ev["FULL"]["slot"],
            "crowding_audit": ev.get("crowding_audit", {}),
        }

    cal_l = list(m0_sp["cal_arr"])
    out["strict_0925_yield"]["Base_4in1_L2L4_Yield0925"] = _sim_tail_with_0925_yield(m0_sp["tdf_30"], m0_sp["dr_30"], cal_l, uni_base, adjc, adjo, 30.0)
    out["strict_0925_yield"]["V2_Final_L2L4_Yield0925"] = _sim_tail_with_0925_yield(m0_sp["tdf_30"], m0_sp["dr_30"], cal_l, uni_v2, adjc, adjo, 30.0)
    return out


def main() -> None:
    t0 = time.time()
    with open(v2p.CACHE_DIR / "step2_v2_results.pkl", "rb") as f:
        s2 = pickle.load(f)
    with open(v2p.CACHE_DIR / "v2_cache_full.pkl", "rb") as f:
        d = pickle.load(f)
    with open(S4_W2_DIR / "_cache/step2_results.pkl", "rb") as f:
        s4_m0 = pickle.load(f)["sim_packs"]["M0_S4_Baseline"]

    adjc, adjo, _, all_dts = sl.load_adjc_and_dates()
    res_map = s2["res_map"]
    best = res_map["V2_Final (DEV_Frozen)"]
    base = res_map["Base_4in1"]

    combo_base = eval_s4_combo(base["_full_dr30"], all_dts, s4_m0)
    combo_v2 = eval_s4_combo(best["_full_dr30"], all_dts, s4_m0)
    mdf, wk_stats = _compute_monthly_and_weekly(
        base["_full_dr30"], best["_full_dr30"], best["_full_picked"], s4_m0, all_dts, d["csi300"], d["csi1000"],
    )
    mdf = mdf.rename(columns={"bare_3in1_pct": "base_4in1_pct", "amp_final_pct": "v2_final_pct", "n_trades_amp": "n_trades_v2", "wr_amp_pct": "wr_v2_pct"})
    mdf.to_csv(v2p.OUT_DIR / "monthly_comparison.csv", index=False)

    s4_tail = run_s4_tail_comparison(base["_full_cands"], best["_full_cands"], adjc, adjo, all_dts)
    print("\n=== S4 SINGLE-SLOT TAIL-INSERTION CHECK (L2+L4) ===")
    for k, v in s4_tail["native_tailfill"].items():
        d25, o26, f_s = v["DEV"], v["OOS"], v["FULL"]
        cr = v["crowding_audit"].get("OOS_2026", {})
        print(f"  [NativeTail] {k:28s} | DEV: {d25['nav']:7.2f}x (MDD {d25['mdd_pct']}%) | OOS: {o26['nav']:6.2f}x (80b {o26['nav_80bps']:5.2f}x, MDD {o26['mdd_pct']}%) | FULL: {f_s['nav']:9.2f}x | crd_out={cr.get('crowded_out_m0_n',0)}")
    for k, v in s4_tail["strict_0925_yield"].items():
        print(f"  [Yield0925 ] {k:28s} | DEV: {v['DEV']['nav']:7.2f}x (MDD {v['DEV']['mdd_pct']}%, fills={v['DEV']['tail_fills']}) | OOS: {v['OOS']['nav']:6.2f}x (MDD {v['OOS']['mdd_pct']}%, fills={v['OOS']['tail_fills']}) | FULL: {v['FULL']['nav']:9.2f}x (yields={v['yield_cnt']})")

    tuned_dof = 14
    summary = {
        "study": "rd_20cm_4in1_plus_astock2_v2_20261204",
        "verdict": "NO-GO_REPLACE_BASE_4IN1",
        "verdict_note": "DEV-frozen V2_Final lifts 2025 DEV (6.19x -> 9.21x, Calmar 26.1 -> 42.8) but drops 2026 BLIND OOS (5.26x -> 2.72x, 80bps 3.51x -> 1.82x, Calmar 17.8 -> 6.9) with zero OOS MDD reduction (28.77% -> 28.77%); Base_4in1 remains production baseline.",
        "gate_v3": {
            "hypothesis": "谁卖：连续大涨>=50%后昨日爆量高换手但今早09:25弱开(<+1%)的L2机构派发股、无4年Top50公募底子且低星球覆盖的锯齿脉冲假机构股(spike_fade)、以及昨日硬利好高开低走负背离板块；谁买：保持Base_4in1四腿骨架不变，在L2同日多票中优先主线反身性与09:25竞价强度前排真机构。何时失效：若连续亏损4笔或2026盲测OOS净值与选股超额显著跑输Base_4in1则判NO-GO维持Base_4in1。",
            "invalidation_rule": "盲测OOS若跑输Base_4in1(5.26x/28.8%回撤)则不替代现役Base_4in1；若实盘连续亏损4笔或近20笔滚动净均益<=0且纯选股超额<=0pp立即停机。",
            "ablation_verified": True,
            "n_trades": int(best["FULL"]["n"]),
            "n_trades_oos": int(best["OOS"]["n"]),
            "tuned_dof": tuned_dof,
            "hygiene_gates": 7,
            "n_over_dof": round(best["FULL"]["n"] / tuned_dof, 2),
            "ml_blackbox_rules": 0,
            "score_monotonicity_spearman": s2["spearman"],
            "max_threshold_cliff_pp": s2["max_cliff"],
            "selection_alpha_oos_pp": s2["sel_alpha_oos_pp"],
            "truncation_drift": s2["trunc_drift"],
            "perturbation_pass_rate": round(s2["pert"]["pass"] / 50.0, 3),
            "pbo": s2["pbo"],
            "pbo_ablation_family": s2["pbo_family"],
            "tie_rate": s2["tie_rate"],
        },
        "d15_metrics": {
            "daily_ew": {
                "dev_pct": best["DEV"]["ew30"]["mean_pct"], "oos_pct": best["OOS"]["ew30"]["mean_pct"],
                "ex3_pct": best["OOS"]["ew30"]["ex3_pct"], "base_pool_oos_pct": s2["base_pool_oos_ew"],
            },
            "slot": {
                "dev_n": best["DEV"]["n"], "dev_nav": best["DEV"]["nav"], "dev_mdd_pct": best["DEV"]["mdd_pct"], "dev_calmar": best["DEV"]["calmar"],
                "oos_n": best["OOS"]["n"], "oos_wr_pct": best["OOS"]["wr_pct"], "oos_pct": best["OOS"]["mean_pct"],
                "ex3_pct": best["OOS"]["ex3_pct"], "oos_nav": best["OOS"]["nav"], "oos_mdd_pct": best["OOS"]["mdd_pct"], "oos_calmar": best["OOS"]["calmar"],
                "full_nav": best["FULL"]["nav"], "full_calmar": best["FULL"]["calmar"],
            },
            "oos": {"mean_pct": best["OOS"]["mean_pct"], "ew_mean_pct": best["OOS"]["ew30"]["mean_pct"], "nav": best["OOS"]["nav"]},
            "ex3": {"slot_oos_pct": best["OOS"]["ex3_pct"], "ew_oos_pct": best["OOS"]["ew30"]["ex3_pct"]},
            "csi300_excess": {"oos_pp": best["OOS"]["csi300_excess_pp"], "dev_pp": best["DEV"]["csi300_excess_pp"], "full_pp": best["FULL"]["csi300_excess_pp"]},
            "csi1000_excess": {"oos_pp": best["OOS"]["csi1000_excess_pp"], "dev_pp": best["DEV"]["csi1000_excess_pp"], "full_pp": best["FULL"]["csi1000_excess_pp"]},
            "stress_80bps": {
                "oos_pct": best["OOS"]["mean_80_pct"], "oos_nav": best["OOS"]["nav_80"],
                "oos_mdd_pct": best["OOS"]["mdd_80_pct"], "ew_oos_pct": best["OOS"]["ew80"]["mean_pct"],
                "full_nav": best["FULL"]["nav_80"],
            },
        },
        "base_4in1_ref": {"DEV": base["DEV"], "OOS": base["OOS"], "FULL": base["FULL"]},
        "ablation_v2": s2["abl_rows"],
        "quintile_oos_means_pct": s2["q5_means"],
        "threshold_cliff": s2["cliff_pts"],
        "perturbation": s2["pert"],
        "s4_combo": {"base_4in1": combo_base, "v2_final": combo_v2},
        "s4_tail_l2l4": s4_tail,
        "weekly_stats": wk_stats,
        "monthly": mdf.to_dict("records"),
    }
    (v2p.OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Step3 DONE in {time.time()-t0:.1f}s] Saved summary.json & monthly_comparison.csv", flush=True)


if __name__ == "__main__":
    main()
