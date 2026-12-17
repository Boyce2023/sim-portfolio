#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_2to3_gates_ablation.py — Full LOO hard-gate ablation for s_2to3 (incl open/psz/C2/S5/reg10d/A1-A4/tox)."""
from __future__ import annotations

import os, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _w5_s61 as s61  # noqa: E402
import _w5_common as w5c  # noqa: E402
import _w5_2to3_lib as l23  # noqa: E402

VARIANTS: list[tuple[str, str, dict[str, Any]]] = [
    ("00_BASE", "base", {}),
    ("G01_open_lo_m85pct", "open_win", {"open_lo": -0.085}),
    ("G02_open_lo_free", "open_win", {"open_lo": -0.105}),
    ("G03_open_hi_le50pct", "open_win", {"open_hi": 0.050}),
    ("G04_open_hi_free_noyz", "open_win", {"open_hi": 0.110}),
    ("G05_open_both_free", "open_win", {"open_lo": -0.105, "open_hi": 0.110}),
    ("G06_psz_lt20", "plate_sz", {"psz_max": 20}),
    ("G07_psz_lt25", "plate_sz", {"psz_max": 25}),
    ("G08_psz_unlim", "plate_sz", {"psz_max": 999}),
    ("G09_c2_sv20_off", "c2_survey", {"c2_mode": "off"}),
    ("G10_c2_sv20_all5y", "c2_survey", {"c2_mode": "all5y20"}),
    ("G11_c2_sv25", "c2_survey", {"c2_mode": "oos25"}),
    ("G12_c2_sv_soft_p10", "c2_survey", {"c2_mode": "soft_p10"}),
    ("G13_s5_anc_off", "s5_regime", {"no_s5_anc": True}),
    ("G14_s5_ref3_off", "s5_regime", {"no_s5_ref3": True}),
    ("G15_s5_both_off", "s5_regime", {"s5_mode": "off"}),
    ("G16_s5_allow_rank2", "s5_regime", {"allow_rank2": True}),
    ("G17_s5_alltime", "s5_regime", {"s5_mode": "alltime"}),
    ("G18_no_reg10d", "reg_veto", {"no_reg10d": True}),
    ("G19_no_w1_a14_le18", "abn_a14", {"no_w1_a18": True}),
]


def _diff_trades_stats(base_df: pd.DataFrame, var_df: pd.DataFrame, vname: str) -> list[dict[str, Any]]:
    b_keys = set(zip(base_df["dt"].astype(str), base_df["c6"].astype(str))) if not base_df.empty else set()
    v_keys = set(zip(var_df["dt"].astype(str), var_df["c6"].astype(str))) if not var_df.empty else set()
    add_mask = [((str(r.dt), str(r.c6)) not in b_keys) for r in var_df.itertuples(index=False)] if not var_df.empty else []
    drp_mask = [((str(r.dt), str(r.c6)) not in v_keys) for r in base_df.itertuples(index=False)] if not base_df.empty else []
    added = var_df.loc[add_mask].copy() if not var_df.empty else pd.DataFrame()
    dropped = base_df.loc[drp_mask].copy() if not base_df.empty else pd.DataFrame()
    out = []
    for wn, lo, hi in w5c.WINDOWS_5Y:
        a = added[(added["dt"] >= lo) & (added["dt"] <= hi)] if not added.empty else pd.DataFrame()
        d = dropped[(dropped["dt"] >= lo) & (dropped["dt"] <= hi)] if not dropped.empty else pd.DataFrame()
        sa = w5c.summarize_trades(a["net_ret_080"].to_numpy(float) if not a.empty else np.array([]))
        sd = w5c.summarize_trades(d["net_ret_080"].to_numpy(float) if not d.empty else np.array([]))
        samp = "; ".join(f"{r.dt}_{r.c6}_{r.name}({r.net_ret_080*100:+.1f}%)" for r in a.head(4).itertuples(index=False)) if not a.empty else ""
        out.append({
            "variant": vname, "window": wn,
            "add_n": sa["n"], "add_wr80%": sa["wr80%"], "add_avg80%": sa["avg80%"], "add_avg120%": sa["avg120%"],
            "add_exTop2_avg80%": sa["exTop2_avg80%"], "add_l8_80%": sa["l8_80%"], "add_pval": sa["pval"],
            "drp_n": sd["n"], "drp_wr80%": sd["wr80%"], "drp_avg80%": sd["avg80%"], "sample_added": samp,
        })
    return out


def main() -> None:
    t0 = time.time()
    ctx = s61.load_s61_ctx()
    env = l23.load_2to3_env(ctx["mkt_amt_t"])
    base_res = l23.eval_2to3_gate_variant(env, {})
    base_top1 = base_res["top1"]
    base_r80_map = {}
    for wn, lo, hi in w5c.WINDOWS_5Y:
        sub = base_top1[(base_top1["dt"] >= lo) & (base_top1["dt"] <= hi)]
        base_r80_map[wn] = sub["net_ret_080"].to_numpy(float) if not sub.empty else np.array([])

    s61_rows: list[dict[str, Any]] = []
    swap_base_nav: dict[tuple[str, str], tuple[float, float]] = {}
    for bk in ("P0", "F_Joint"):
        v2b = ctx["v2_p0"] if bk == "P0" else ctx["v2_fj"]
        v3b = ctx["v3_p0"] if bk == "P0" else ctx["v3_fj"]
        veb = ctx["ve_p0"] if bk == "P0" else ctx["ve_fj"]
        rt, _ = s61.eval_s61_one(ctx, "00_TRUE_BASE", bk, v2b, v3b, veb)
        for r in rt:
            s61_rows.append({**r, "group": "base", "drop_n": 0, "add_n": 0, "swap_n": 0, "casc_n": 0, "dropped": "", "added": "", "d_nav_120x": 1.0, "d_casc_120x": 1.0})

    st_rows, diff_rows = [], []
    for vname, grp, spec in VARIANTS:
        res = base_res if vname == "00_BASE" else l23.eval_2to3_gate_variant(env, spec)
        vt = res["top1"]
        for wn, lo, hi in w5c.WINDOWS_5Y:
            sub = vt[(vt["dt"] >= lo) & (vt["dt"] <= hi)] if not vt.empty else pd.DataFrame()
            vr80 = sub["net_ret_080"].to_numpy(float) if not sub.empty else np.array([])
            wp = w5c.welch_diff_pval(vr80, base_r80_map[wn]) if vname != "00_BASE" else 1.0
            st_rows.append({"variant": vname, "group": grp, "window": wn, "cand_pre_s5": res["cand_pre_s5"], **res["perf"][wn], "welch_p_vs_base": round(wp, 5)})
        if vname != "00_BASE":
            diff_rows.extend(_diff_trades_stats(base_top1, vt, vname))

        for bk in ("P0", "F_Joint"):
            v2n, v3n, ven = w5c.swap_strategy_in_s61(ctx, "2to3", res["s61_df"], 4.0, bk)
            rn, tn = s61.eval_s61_one(ctx, vname, bk, v2n, v3n, ven)
            tmap = {x["epoch"]: x for x in tn}
            if vname == "00_BASE":
                for r in rn:
                    swap_base_nav[(bk, r["window"])] = (r["nav_120x"], r["casc_120x"])
            for r in rn:
                bn, bc = swap_base_nav[(bk, r["window"])]
                ep = "M2" if r["window"] == "M2_IS" else ("Ext26" if r["window"] == "Ext26" else "M3")
                tr = tmap.get(ep, {})
                s61_rows.append({
                    **r, "group": grp,
                    "drop_n": tr.get("drop_n", 0), "add_n": tr.get("add_n", 0),
                    "swap_n": tr.get("swap_n", 0), "casc_n": tr.get("casc_n", 0),
                    "dropped": tr.get("dropped", ""), "added": tr.get("added", ""),
                    "d_nav_120x": round(r["nav_120x"] / max(1e-9, bn), 4),
                    "d_casc_120x": round(r["casc_120x"] / max(1e-9, bc), 4),
                })
        print(f"  [{vname:22s}] 5Y={res['perf']['5Y']['slot_nav120x']:6.2f}x IS={res['perf']['IS_21_24']['slot_nav120x']:5.2f}x OOS={res['perf']['OOS_25_26']['slot_nav120x']:5.2f}x n={res['perf']['5Y']['n']}", flush=True)

    df_st = pd.DataFrame(st_rows)
    m5 = (df_st["window"] == "5Y") & (df_st["variant"] != "00_BASE")
    df_st.loc[m5, "bh_q_5y"] = np.round(w5c.bh_fdr(df_st.loc[m5, "welch_p_vs_base"].to_numpy()), 5)
    df_st.to_csv(OUT_DIR / "s2to3_gates_ablation.csv", index=False)
    pd.DataFrame(s61_rows).to_csv(OUT_DIR / "s2to3_gates_s61.csv", index=False)
    df_df = pd.DataFrame(diff_rows)
    m5d = df_df["window"] == "5Y"
    df_df.loc[m5d, "bh_q_add_5y"] = np.round(w5c.bh_fdr(df_df.loc[m5d, "add_pval"].to_numpy()), 5)
    df_df.to_csv(OUT_DIR / "s2to3_blocked_trades_dissection.csv", index=False)
    print(f"[STEP2 DONE] {len(VARIANTS)} variants in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
