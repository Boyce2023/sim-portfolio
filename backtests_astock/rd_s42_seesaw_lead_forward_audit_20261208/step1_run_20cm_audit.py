#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_run_20cm_audit.py — Independent DEV->OOS blind audit of Factor A & B on S4.2 three 20cm legs."""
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

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
S42_20_DIR = SIM / "backtests_astock/rd_s42_mainline_table2_20cm_audit_20261204"
AUDIT_CAP_DIR = SIM / "backtests_astock/rd_20cm_l2_l4_independent_cap_audit_20261204"
U31_DIR = SIM / "backtests_astock/rd_20cm_unified_3in1_amp_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"

for _p in (str(OUT_DIR), str(S42_20_DIR), str(AUDIT_CAP_DIR), str(U31_DIR), str(YF_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _audit_lib as alib  # noqa: E402
import _seesaw_lead_pit as slp  # noqa: E402
import _u31_data_lib as pdl  # noqa: E402
import _u31_sim_lib as sl  # noqa: E402
import _variants_lib as vl  # noqa: E402

LEGS = ("L4_V11_DeepOpen", "L2_Inst", "L1_LowOpen")
LEG_TO_SID = {
    "L4_V11_DeepOpen": "s_20cm_l4_v11",
    "L2_Inst": "s_20cm_l2_inst",
    "L1_LowOpen": "s_20cm_l1_lowopen",
}


def eval_20cm_epoch(
    cands: pd.DataFrame,
    d: dict[str, Any],
    adjc: dict[tuple[str, str], float],
    cal: list[str],
    lo_d: str,
    hi_d: str,
) -> dict[str, Any]:
    sub = cands[(cands["dt"] >= lo_d) & (cands["dt"] <= hi_d)].copy()
    r30 = sl.simulate_unified_slots(sub, cal, adjc, d["csi300"], d["csi1000"], n_slots=1, fee_bps=30.0, mode="fifo")
    r80 = sl.simulate_unified_slots(sub, cal, adjc, d["csi300"], d["csi1000"], n_slots=1, fee_bps=80.0, mode="fifo")
    return {
        "n": int(r30["n"]), "wr_pct": float(r30["wr_pct"]),
        "avg_30bps_pct": float(r30["mean_pct"]), "avg_80bps_pct": float(r80["mean_pct"]),
        "ex3_pct": float(r30["ex3_pct"]), "ex3_80bps_pct": float(r80["ex3_pct"]),
        "nav": float(r30["nav"]), "nav_80bps": float(r80["nav"]),
        "mdd_pct": float(r30["mdd_pct"]), "mdd_80bps_pct": float(r80["mdd_pct"]),
        "calmar": float(r30["calmar"]), "csi300_excess_pp": float(r30["csi300_excess_pp"]),
        "_picked": r30["picked_df"],
    }


def build_cands_20cm(
    feat_df: pd.DataFrame,
    leg: str,
    expr: str,
    pert_pts: tuple[float, ...] | None = None,
    q_mult: float = 1.0,
    ex4_thr: float = -0.02,
    use_ret_yang: bool = False,
) -> tuple[pd.DataFrame, int]:
    delta, trig = vl.compute_delta(feat_df, expr, pert_pts=pert_pts, q_mult=q_mult, ex4_thr=ex4_thr, use_ret_yang=use_ret_yang)
    s = feat_df["score_uni"].to_numpy(float) + delta
    f = feat_df[s >= 70.0].copy()
    f["_sc"] = s[s >= 70.0]
    out = pd.DataFrame({
        "dt": f["dt"], "exit_dt": f["ed_use"], "hhmm": 925, "c6": f["c6"],
        "name": f["name"], "ret_gross": (1.0 + f["ret_use"]) / (1.0 - 0.003) - 1.0,
        "score": f["_sc"], "tie_bps": f["tie_bps"], "buy_ao": f["adj_open"], "leg": leg,
    })
    out = out.sort_values(["dt", "c6", "score", "tie_bps"], ascending=[True, True, False, False], kind="mergesort")
    return out.drop_duplicates(["dt", "c6"], keep="first").reset_index(drop=True), trig


def dev_qualifies(base_dev: dict[str, Any], var_dev: dict[str, Any]) -> bool:
    changed = (var_dev["n"] != base_dev["n"]) or (var_dev["nav"] != base_dev["nav"]) or (var_dev["nav_80bps"] != base_dev["nav_80bps"])
    return bool(
        changed
        and (var_dev["nav"] >= base_dev["nav"] * 1.001)
        and (var_dev["nav_80bps"] >= base_dev["nav_80bps"] * 1.001)
        and (var_dev["ex3_pct"] >= base_dev["ex3_pct"] - 0.10)
        and (var_dev["mdd_pct"] <= base_dev["mdd_pct"] + 3.0)
    )


def _strip_picked(m: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in m.items() if k != "_picked"}


def main() -> None:
    t0 = time.time()
    d, _, adjc, all_dts, _ = alib.load_and_verify_pit_data()
    cache = pickle.load(open(S42_20_DIR / "_cache/leg_audit_cache.pkl", "rb"))
    pit_fac = slp.build_or_load_pit_factors(force=False)
    cal_dev = [x for x in all_dts if pdl.DEV_LO <= x <= pdl.DEV_HI]
    cal_oos = [x for x in all_dts if pdl.OOS_LO <= x <= pdl.OOS_HI]

    all_rows, out_json = [], {}
    for leg in LEGS:
        sid = LEG_TO_SID[leg]
        raw_df = cache["leg_feat_dfs"][leg].copy()
        fac_df = slp.attach_factors(raw_df, pit_fac, dt_col="dt", c6_col="c6")
        feat_df = pd.concat([raw_df.reset_index(drop=True), fac_df.reset_index(drop=True)], axis=1)

        # 1) Evaluate BASE + single-factor variants strictly on DEV only
        dev_evals: dict[str, dict[str, Any]] = {}
        for vn in vl.VARIANTS_20CM:
            cands, trig = build_cands_20cm(feat_df, leg, vn)
            dev_m = eval_20cm_epoch(cands, d, adjc, cal_dev, pdl.DEV_LO, pdl.DEV_HI)
            dev_evals[vn] = {"m": dev_m, "trig": trig, "cands": cands}

        base_dev = dev_evals["BASE"]["m"]
        pass_a = [vn for vn in vl.VARIANTS_20CM if vn.startswith("A_") and dev_qualifies(base_dev, dev_evals[vn]["m"])]
        pass_b = [vn for vn in vl.VARIANTS_20CM if vn.startswith("B_") and dev_qualifies(base_dev, dev_evals[vn]["m"])]
        cand_exprs = list(vl.VARIANTS_20CM)
        if pass_a and pass_b:
            best_a = max(pass_a, key=lambda k: dev_evals[k]["m"]["nav_80bps"])
            best_b = max(pass_b, key=lambda k: dev_evals[k]["m"]["nav_80bps"])
            combo = f"{best_a}+{best_b}"
            cands_c, trig_c = build_cands_20cm(feat_df, leg, combo)
            dev_evals[combo] = {"m": eval_20cm_epoch(cands_c, d, adjc, cal_dev, pdl.DEV_LO, pdl.DEV_HI), "trig": trig_c, "cands": cands_c}
            cand_exprs.append(combo)

        qual_all = [vn for vn in cand_exprs[1:] if dev_qualifies(base_dev, dev_evals[vn]["m"])]
        frozen_var = max(qual_all, key=lambda k: dev_evals[k]["m"]["nav_80bps"]) if qual_all else "BASE"
        non_base_changed = [vn for vn in cand_exprs[1:] if dev_evals[vn]["m"]["n"] != base_dev["n"] or dev_evals[vn]["m"]["nav"] != base_dev["nav"]]
        diag_var = frozen_var if frozen_var != "BASE" else (max(non_base_changed, key=lambda k: dev_evals[k]["m"]["nav_80bps"]) if non_base_changed else "BASE")

        # 2) Single blind OOS evaluation for BASE, frozen_var/diag_var, and logging all variants
        oos_evals: dict[str, dict[str, Any]] = {}
        for vn in cand_exprs:
            oos_evals[vn] = eval_20cm_epoch(dev_evals[vn]["cands"], d, adjc, cal_oos, pdl.OOS_LO, pdl.OOS_HI)
            dm, om = dev_evals[vn]["m"], oos_evals[vn]
            dd = vl.compute_trade_diff(base_dev["_picked"], dm["_picked"], cal_dev, pdl.DEV_LO, pdl.DEV_HI)
            do = vl.compute_trade_diff(oos_evals["BASE"]["_picked"], om["_picked"], cal_oos, pdl.OOS_LO, pdl.OOS_HI)
            all_rows.append({
                "sid": sid, "leg": leg, "variant": vn, "frozen_winner": (vn == frozen_var),
                "dev_qual": (vn in qual_all), "trig_raw": dev_evals[vn]["trig"],
                "dev_n": dm["n"], "dev_wr": dm["wr_pct"], "dev_30": dm["avg_30bps_pct"], "dev_80": dm["avg_80bps_pct"],
                "dev_ex3": dm["ex3_pct"], "dev_nav": dm["nav"], "dev_nav80": dm["nav_80bps"], "dev_mdd": dm["mdd_pct"], "dev_mdd80": dm["mdd_80bps_pct"],
                "dev_drop": dd["dropped"]["n"], "dev_add": dd["added"]["n"], "dev_emp_d": dd["empty_days_delta"],
                "oos_n": om["n"], "oos_wr": om["wr_pct"], "oos_30": om["avg_30bps_pct"], "oos_80": om["avg_80bps_pct"],
                "oos_ex3": om["ex3_pct"], "oos_nav": om["nav"], "oos_nav80": om["nav_80bps"], "oos_mdd": om["mdd_pct"], "oos_mdd80": om["mdd_80bps_pct"],
                "oos_drop": do["dropped"]["n"], "oos_add": do["added"]["n"], "oos_emp_d": do["empty_days_delta"],
            })

        # 3) Neighborhood +-2 & 50x perturbation on diag_var
        nb_rows, pert_summary = [], None
        if diag_var != "BASE":
            for lbl, pts in vl.neighborhood_variants(diag_var):
                cn, _ = build_cands_20cm(feat_df, leg, diag_var, pert_pts=pts)
                dm_n = eval_20cm_epoch(cn, d, adjc, cal_dev, pdl.DEV_LO, pdl.DEV_HI)
                om_n = eval_20cm_epoch(cn, d, adjc, cal_oos, pdl.OOS_LO, pdl.OOS_HI)
                nb_rows.append({"label": lbl, "dev": _strip_picked(dm_n), "oos": _strip_picked(om_n)})

            rng = np.random.default_rng(20261208)
            base_pts = [float(t.split("_")[2][1:]) for t in diag_var.split("+")]
            b_dn, b_dn80 = base_dev["nav"], base_dev["nav_80bps"]
            b_on, b_on80 = oos_evals["BASE"]["nav"], oos_evals["BASE"]["nav_80bps"]
            bd30 = bd80 = bo30 = bo80 = bboth = 0
            o80_vals = []
            for _ in range(50):
                p_pts = tuple(max(0.5, w + float(rng.uniform(-2.0, 2.0))) for w in base_pts)
                qm = float(rng.uniform(0.92, 1.08))
                et = float(rng.uniform(-0.025, -0.015))
                cp, _ = build_cands_20cm(feat_df, leg, diag_var, pert_pts=p_pts, q_mult=qm, ex4_thr=et)
                dp = eval_20cm_epoch(cp, d, adjc, cal_dev, pdl.DEV_LO, pdl.DEV_HI)
                op = eval_20cm_epoch(cp, d, adjc, cal_oos, pdl.OOS_LO, pdl.OOS_HI)
                o80_vals.append(op["nav_80bps"])
                if dp["nav"] > b_dn: bd30 += 1
                if dp["nav_80bps"] > b_dn80: bd80 += 1
                if op["nav"] > b_on: bo30 += 1
                if op["nav_80bps"] > b_on80: bo80 += 1
                if dp["nav_80bps"] > b_dn80 and op["nav_80bps"] > b_on80: bboth += 1
            pert_summary = {
                "n_iter": 50, "beat_dev_30": bd30, "beat_dev_80": bd80,
                "beat_oos_30": bo30, "beat_oos_80": bo80, "beat_both_80": bboth,
                "oos_80_med": round(float(np.median(o80_vals)), 4),
                "oos_80_p10": round(float(np.percentile(o80_vals, 10)), 4),
            }

        dd_d = vl.compute_trade_diff(base_dev["_picked"], dev_evals[diag_var]["m"]["_picked"], cal_dev, pdl.DEV_LO, pdl.DEV_HI)
        dd_o = vl.compute_trade_diff(oos_evals["BASE"]["_picked"], oos_evals[diag_var]["_picked"], cal_oos, pdl.OOS_LO, pdl.OOS_HI)
        out_json[sid] = {
            "leg": leg, "frozen_winner": frozen_var, "diag_var": diag_var,
            "base": {"dev": _strip_picked(base_dev), "oos": _strip_picked(oos_evals["BASE"])},
            "diag": {"dev": _strip_picked(dev_evals[diag_var]["m"]), "oos": _strip_picked(oos_evals[diag_var])},
            "diff_dev": dd_d, "diff_oos": dd_o, "neighborhood": nb_rows, "pert_50x": pert_summary,
        }
        bm, dm_f, bo, om_f = base_dev, dev_evals[diag_var]["m"], oos_evals["BASE"], oos_evals[diag_var]
        print(f"\n[{sid}] frozen_DEV={frozen_var} diag={diag_var}", flush=True)
        print(f"  BASE DEV: n={bm['n']} wr={bm['wr_pct']}% 30b={bm['avg_30bps_pct']}% nav={bm['nav']}x (80b={bm['nav_80bps']}x) mdd={bm['mdd_pct']}%", flush=True)
        print(f"  DIAG DEV: n={dm_f['n']} wr={dm_f['wr_pct']}% 30b={dm_f['avg_30bps_pct']}% nav={dm_f['nav']}x (80b={dm_f['nav_80bps']}x) mdd={dm_f['mdd_pct']}% | diff=-{dd_d['dropped']['n']}/+{dd_d['added']['n']}", flush=True)
        print(f"  BASE OOS: n={bo['n']} wr={bo['wr_pct']}% 30b={bo['avg_30bps_pct']}% nav={bo['nav']}x (80b={bo['nav_80bps']}x) mdd={bo['mdd_pct']}%", flush=True)
        print(f"  DIAG OOS: n={om_f['n']} wr={om_f['wr_pct']}% 30b={om_f['avg_30bps_pct']}% nav={om_f['nav']}x (80b={om_f['nav_80bps']}x) mdd={om_f['mdd_pct']}% | diff=-{dd_o['dropped']['n']}/+{dd_o['added']['n']}", flush=True)
        if pert_summary:
            print(f"  PERT 50x: dev80={pert_summary['beat_dev_80']}/50 oos80={pert_summary['beat_oos_80']}/50 both80={pert_summary['beat_both_80']}/50", flush=True)

    pd.DataFrame(all_rows).to_csv(OUT_DIR / "20cm_all_variants.csv", index=False)
    (OUT_DIR / "20cm_audit_results.json").write_text(json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Step 1 DONE in {time.time() - t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
