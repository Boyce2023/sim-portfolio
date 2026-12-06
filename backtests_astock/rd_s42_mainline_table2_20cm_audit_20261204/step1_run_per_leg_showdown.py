#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_run_per_leg_showdown.py — Independent per-leg audit of Table 2 mainline & big-cap siphon on S4.2 20cm."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _s42_table2_lib as t2l  # noqa: E402
import _audit_lib as alib  # noqa: E402
import _u31_data_lib as pdl  # noqa: E402
import step1_run_20cm_legs_audit as s1  # noqa: E402


def _run_one_variant(
    feat_df: pd.DataFrame, leg: str, vn: str, dev_q: dict[str, float],
    d: dict[str, Any], adjc: dict[tuple[str, str], float], all_dts: list[str],
    base_ev: dict[str, Any] | None, base_cands: pd.DataFrame | None,
    cal_dev: list[str], cal_oos: list[str],
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    cands, trig, prom = t2l.apply_table2_variant(feat_df, leg, vn, dev_q)
    ev = alib.eval_standalone_d15(cands, d, adjc, all_dts, n_slots=1, sim_mode="fifo")
    d25 = s1._extract_epoch_row(ev, "dev_2025")
    o26 = s1._extract_epoch_row(ev, "oos_2026")
    d25["mdd_80bps_pct"] = float(ev["dev_2025"]["mdd_80bps_pct"])
    o26["mdd_80bps_pct"] = float(ev["oos_2026"]["mdd_80bps_pct"])
    d25["ex3_80bps_pct"] = float(ev["dev_2025"]["ex3_80bps_pct"])
    o26["ex3_80bps_pct"] = float(ev["oos_2026"]["ex3_80bps_pct"])
    d25["csi300_excess_pp"] = float(ev["dev_2025"]["csi300_excess_pp"])
    o26["csi300_excess_pp"] = float(ev["oos_2026"]["csi300_excess_pp"])

    b_ev = base_ev if base_ev is not None else ev
    b_c = base_cands if base_cands is not None else cands
    diff_dev = t2l.compute_empty_day_and_refill_diff(b_ev["dev_2025"]["_picked"], ev["dev_2025"]["_picked"], b_c, prom, cal_dev, pdl.DEV_LO, pdl.DEV_HI)
    diff_oos = t2l.compute_empty_day_and_refill_diff(b_ev["oos_2026"]["_picked"], ev["oos_2026"]["_picked"], b_c, prom, cal_oos, pdl.OOS_LO, pdl.OOS_HI)
    return {
        "leg": leg, "sid": t2l.LEG_TO_SID[leg], "variant": vn, "trig_raw": int(trig),
        "dev_2025": d25, "oos_2026": o26, "diff_dev": diff_dev, "diff_oos": diff_oos,
    }, ev, cands


def main() -> None:
    t0 = time.time()
    d, ns, adjc, all_dts, pit_info = alib.load_and_verify_pit_data()
    sw2_df, mkt_day, sw2_map, dev_q, prev_map, zq_df, pit_meta = t2l.load_table2_and_zsxq_pit()
    cal_dev = [x for x in all_dts if pdl.DEV_LO <= x <= pdl.DEV_HI]
    cal_oos = [x for x in all_dts if pdl.OOS_LO <= x <= pdl.OOS_HI]

    showdown_rows: list[dict[str, Any]] = []
    empty_rows: list[dict[str, Any]] = []
    leg_results: dict[str, Any] = {}
    leg_feat_dfs: dict[str, pd.DataFrame] = {}
    l4_s42_cache: pd.DataFrame | None = None
    passing_specs: dict[str, list[str]] = {}

    for leg in t2l.LEGS:
        print(f"\n=== Independent Audit: {leg} ({t2l.LEG_TO_SID[leg]}) ===", flush=True)
        feat_df = t2l.build_s42_leg_df(d, ns, leg, sw2_df, mkt_day, sw2_map, prev_map, zq_df)
        leg_feat_dfs[leg] = feat_df
        if leg == "L4_V11_DeepOpen":
            l4_s42_cache = feat_df[["dt", "c6", "b1_250", "b2_clean"]].copy()

        base_rec, base_ev, base_cands = _run_one_variant(feat_df, leg, "BASE", dev_q, d, adjc, all_dts, None, None, cal_dev, cal_oos)
        base_rec["verdict"] = "BASE"
        leg_vars: dict[str, Any] = {"BASE": base_rec}
        pass_a: list[tuple[float, str]] = []
        pass_b: list[tuple[float, str]] = []

        for vn in t2l.VARIANTS[1:]:
            rec, _, _ = _run_one_variant(feat_df, leg, vn, dev_q, d, adjc, all_dts, base_ev, base_cands, cal_dev, cal_oos)
            ok = t2l.check_pass_both_epochs(base_rec, rec)
            rec["verdict"] = "GO" if ok else "NO-GO"
            leg_vars[vn] = rec
            if ok:
                gain = (rec["dev_2025"]["nav"] / base_rec["dev_2025"]["nav"] - 1.0) + (rec["oos_2026"]["nav_80bps"] / base_rec["oos_2026"]["nav_80bps"] - 1.0)
                if vn.startswith("A"):
                    pass_a.append((gain, vn))
                else:
                    pass_b.append((gain, vn))

        # C1_Combo: ONLY combine if BOTH A-family and B-family pass individually on this leg
        if pass_a and pass_b:
            best_a = max(pass_a)[1]
            best_b = max(pass_b)[1]
            combo_name = f"C1_Combo({best_a}+{best_b})"
            combo_expr = f"{best_a}+{best_b}"
            rec_c, _, _ = _run_one_variant(feat_df, leg, combo_expr, dev_q, d, adjc, all_dts, base_ev, base_cands, cal_dev, cal_oos)
            rec_c["variant"] = combo_name
            rec_c["combo_expr"] = combo_expr
            ok_c = t2l.check_pass_both_epochs(base_rec, rec_c)
            rec_c["verdict"] = "GO" if ok_c else "NO-GO"
            leg_vars[combo_name] = rec_c

        leg_go = [k for k, v in leg_vars.items() if v["verdict"] == "GO"]
        passing_specs[leg] = leg_go

        for vn, rec in leg_vars.items():
            d25, o26 = rec["dev_2025"], rec["oos_2026"]
            dd, do = rec["diff_dev"], rec["diff_oos"]
            showdown_rows.append({
                "leg": leg, "sid": rec["sid"], "variant": vn, "verdict": rec["verdict"], "trig_raw": rec["trig_raw"],
                "dev_n": d25["n"], "dev_wr": d25["wr_pct"], "dev_30": d25["avg_30bps_pct"], "dev_80": d25["avg_80bps_pct"],
                "dev_ex3": d25["ex3_pct"], "dev_nav": d25["nav"], "dev_nav80": d25["nav_80bps"], "dev_mdd": d25["mdd_pct"],
                "dev_drop_refill": f"-{dd['dropped_n']}/+{dd['refilled_n']}", "dev_empty_delta": dd["empty_days_delta"],
                "oos_n": o26["n"], "oos_wr": o26["wr_pct"], "oos_30": o26["avg_30bps_pct"], "oos_80": o26["avg_80bps_pct"],
                "oos_ex3": o26["ex3_pct"], "oos_nav": o26["nav"], "oos_nav80": o26["nav_80bps"], "oos_mdd": o26["mdd_pct"],
                "oos_drop_refill": f"-{do['dropped_n']}/+{do['refilled_n']}", "oos_empty_delta": do["empty_days_delta"],
            })
            for ep_lbl, df_diff in [("DEV_2025", dd), ("OOS_2026", do)]:
                empty_rows.append({"leg": leg, "sid": rec["sid"], "variant": vn, "verdict": rec["verdict"], "epoch": ep_lbl, **df_diff})
            print(
                f"  {vn:22s} [{rec['verdict']:5s}] trig={rec['trig_raw']:5d} | "
                f"DEV: n={d25['n']:2d} nav={d25['nav']:5.3f}x(80b {d25['nav_80bps']:5.3f}x) avg30={d25['avg_30bps_pct']:5.2f}% ex3={d25['ex3_pct']:5.2f}% empΔ={dd['empty_days_delta']:+3d} (-{dd['dropped_n']}/+{dd['refilled_n']}) | "
                f"OOS: n={o26['n']:2d} nav={o26['nav']:5.3f}x(80b {o26['nav_80bps']:5.3f}x) avg30={o26['avg_30bps_pct']:5.2f}% ex3={o26['ex3_pct']:5.2f}% empΔ={do['empty_days_delta']:+3d} (-{do['dropped_n']}/+{do['refilled_n']})",
                flush=True,
            )
        leg_results[leg] = leg_vars

    cache_dir = OUT_DIR / "_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    with open(cache_dir / "leg_audit_cache.pkl", "wb") as f:
        pickle.dump({"leg_feat_dfs": leg_feat_dfs, "l4_s42_cache": l4_s42_cache, "dev_q": dev_q, "pit_info": pit_info, "pit_meta": pit_meta}, f)

    pd.DataFrame(showdown_rows).to_csv(OUT_DIR / "per_leg_showdown.csv", index=False)
    pd.DataFrame(empty_rows).to_csv(OUT_DIR / "empty_day_diff_audit.csv", index=False)
    (OUT_DIR / "leg_results.json").write_text(
        json.dumps({"pit_info": pit_info, "pit_meta": pit_meta, "passing_specs": passing_specs, "legs": leg_results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\n[Step 1 DONE in {time.time() - t0:.1f}s] passing_specs={passing_specs}", flush=True)


if __name__ == "__main__":
    main()
