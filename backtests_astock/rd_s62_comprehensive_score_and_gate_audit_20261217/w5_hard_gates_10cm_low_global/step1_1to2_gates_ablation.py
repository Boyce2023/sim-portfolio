#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_1to2_gates_ablation.py — Full Leave-One-Out hard-gate ablation for s_1to2."""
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
import _w5_1to2_lib as l12  # noqa: E402


VARIANTS: list[tuple[str, str, dict[str, Any]]] = [
    ("00_BASE", "base", {}),
    ("G01_no_mcap_lo_lt18", "hard_phys", {"no_mcap_lo": True}),
    ("G02_no_mcap_hi_gt220", "hard_phys", {"no_mcap_hi": True}),
    ("G03_no_mcap_both", "hard_phys", {"no_mcap_lo": True, "no_mcap_hi": True}),
    ("G04_no_close_gt60", "hard_phys", {"no_close60": True}),
    ("G05_no_to_gt20", "hard_phys", {"no_to20": True}),
    ("G06_no_nuclear_halt", "mkt_halt", {"no_nuclear_halt": True}),
    ("G07_no_promo_freeze", "mkt_halt", {"no_promo_freeze": True}),
    ("G08_no_v20_fb20_pen25", "cross_pen", {"no_v20_fb20": True}),
    ("G09_open_lo_gt0pct", "open_win", {"open_mode": "lo_0"}),
    ("G10_open_lo_free", "open_win", {"open_mode": "lo_free"}),
    ("G11_open_hi_le95pct", "open_win", {"open_mode": "hi_95"}),
    ("G12_open_hi_free_noyz", "open_win", {"open_mode": "hi_free"}),
    ("G13_no_fbdom295", "branch", {"no_fbdom": True}),
    ("G14_no_cap90_yizi_pen25", "cross_pen", {"no_cap90": True}),
    ("G15_no_outsider_tech20", "cross_pen", {"no_outsider20": True}),
    ("G16_s1c_off", "exit_s1c", {"s1c_mode": "off"}),
    ("G17_s1c_all5y_13t", "exit_s1c", {"s1c_mode": "all5y_13t"}),
    ("G18_s1c_alltime", "exit_s1c", {"s1c_mode": "alltime"}),
    ("G19_nbad_all_off", "tox_notice", {"nbad_mode": "off"}),
    ("G20_nbad_release_acct", "tox_notice", {"nbad_mode": "release_acct"}),
    ("G21_nbad_true_evil_only", "tox_notice", {"nbad_mode": "true_evil_only"}),
    ("G22_no_w1_a14_le18", "abn_a14", {"no_w1_a18": True}),
    ("G23_no_tight37", "purifier", {"no_tight37": True}),
    ("G24_no_l1_event", "purifier", {"no_l1": True}),
    ("G25_no_l2_dying", "purifier", {"no_l2": True}),
    ("G26_no_l3_peers", "purifier", {"no_l3": True}),
    ("G27_no_nd_rank", "purifier", {"no_nd": True}),
    ("G28_no_struct_blk", "branch", {"no_struct": True}),
    ("G29_no_monday_branch", "branch", {"no_mon": True}),
    ("G30_no_t2_branch", "branch", {"no_t2": True}),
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
    env = l12.load_1to2_env(ctx["mkt_amt_t"])

    base_res = l12.eval_1to2_gate_variant(env, {})
    base_all = base_res["df_all"]
    base_r80_map = {}
    for wn, lo, hi in w5c.WINDOWS_5Y:
        sub = base_all[(base_all["dt"] >= lo) & (base_all["dt"] <= hi)]
        base_r80_map[wn] = sub["net_ret_080"].to_numpy(float) if not sub.empty else np.array([])

    # Also record true S6.1 baseline vs swap S6.1 baseline
    s61_rows: list[dict[str, Any]] = []
    swap_base_nav: dict[tuple[str, str], tuple[float, float]] = {}
    for bk in ("P0", "F_Joint"):
        v2b = ctx["v2_p0"] if bk == "P0" else ctx["v2_fj"]
        v3b = ctx["v3_p0"] if bk == "P0" else ctx["v3_fj"]
        veb = ctx["ve_p0"] if bk == "P0" else ctx["ve_fj"]
        rt, _ = s61.eval_s61_one(ctx, "00_TRUE_BASE", bk, v2b, v3b, veb)
        for r in rt:
            s61_rows.append({**r, "group": "base", "drop_n": 0, "add_n": 0, "swap_n": 0, "casc_n": 0, "dropped": "", "added": "", "d_nav_120x": 1.0, "d_casc_120x": 1.0})

    st_rows: list[dict[str, Any]] = []
    diff_rows: list[dict[str, Any]] = []

    for vname, grp, spec in VARIANTS:
        res = base_res if vname == "00_BASE" else l12.eval_1to2_gate_variant(env, spec)
        vdf = res["df_all"]
        for wn, lo, hi in w5c.WINDOWS_5Y:
            sub = vdf[(vdf["dt"] >= lo) & (vdf["dt"] <= hi)] if not vdf.empty else pd.DataFrame()
            vr80 = sub["net_ret_080"].to_numpy(float) if not sub.empty else np.array([])
            wp = w5c.welch_diff_pval(vr80, base_r80_map[wn]) if vname != "00_BASE" else 1.0
            st_rows.append({
                "variant": vname, "group": grp, "window": wn,
                "pass_cand_h": res["pass_h_n"], "pass_cand_t": res["pass_t_n"],
                **res["perf"][wn], "welch_p_vs_base": round(wp, 5),
            })
        if vname != "00_BASE":
            diff_rows.extend(_diff_trades_stats(base_all, vdf, vname))

        for bk in ("P0", "F_Joint"):
            v2n, v3n, ven = w5c.swap_strategy_in_s61(ctx, "1to2", res["s61_df"], 5.0, bk)
            rn, tn = s61.eval_s61_one(ctx, vname, bk, v2n, v3n, ven)
            tmap = {x["epoch"]: x for x in tn}
            if vname == "00_BASE":
                for r in rn:
                    swap_base_nav[(bk, r["window"])] = (r["nav_120x"], r["casc_120x"])
            for r in rn:
                bn, bc = swap_base_nav[(bk, r["window"])]
                ep = "M2" if r["window"] == "M2_IS" else ("Ext26" if r["window"] == "Ext26" else ("M3" if r["window"] in ("M3_OOS", "2026", "2026H2") else "M3"))
                tr = tmap.get(ep, {})
                s61_rows.append({
                    **r, "group": grp,
                    "drop_n": tr.get("drop_n", 0), "add_n": tr.get("add_n", 0),
                    "swap_n": tr.get("swap_n", 0), "casc_n": tr.get("casc_n", 0),
                    "dropped": tr.get("dropped", ""), "added": tr.get("added", ""),
                    "d_nav_120x": round(r["nav_120x"] / max(1e-9, bn), 4),
                    "d_casc_120x": round(r["casc_120x"] / max(1e-9, bc), 4),
                })
        print(f"  [{vname:25s}] 5Y={res['perf']['5Y']['slot_nav120x']:7.2f}x IS={res['perf']['IS_21_24']['slot_nav120x']:5.2f}x OOS={res['perf']['OOS_25_26']['slot_nav120x']:6.2f}x", flush=True)

    df_st = pd.DataFrame(st_rows)
    m5 = (df_st["window"] == "5Y") & (df_st["variant"] != "00_BASE")
    df_st.loc[m5, "bh_q_5y"] = np.round(w5c.bh_fdr(df_st.loc[m5, "welch_p_vs_base"].to_numpy()), 5)
    df_st.to_csv(OUT_DIR / "s1to2_gates_ablation.csv", index=False)
    pd.DataFrame(s61_rows).to_csv(OUT_DIR / "s1to2_gates_s61.csv", index=False)
    df_df = pd.DataFrame(diff_rows)
    m5d = df_df["window"] == "5Y"
    df_df.loc[m5d, "bh_q_add_5y"] = np.round(w5c.bh_fdr(df_df.loc[m5d, "add_pval"].to_numpy()), 5)
    df_df.to_csv(OUT_DIR / "s1to2_blocked_trades_dissection.csv", index=False)
    print(f"[STEP1 DONE] {len(VARIANTS)} variants in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
