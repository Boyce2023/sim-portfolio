#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_jiushi_v22_merge_test.py — Jiushi (Policy/Surge Bottom Reversal) 8th Strategy
Integration & Non-Crowding Audit inside Real V22.0 Single-Slot Engine,
with Head-to-Head CSI1000 4.0x IM Futures (and 1x/1.5x/2x/3x + ChiNext) Benchmarks.

Strictly zero yfinance (D12). Read-only on all upstream/production files.
Outputs only to v22_jiushi_short_20261201/reports/step2_jiushi_v22_merge.{json,md}.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REP_DIR = os.path.join(THIS_DIR, "reports")
os.makedirs(REP_DIR, exist_ok=True)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import _jiushi_lib as jl  # noqa: E402
import _v22_engine as v22  # noqa: E402

POOLS_5 = [
    "P1_20cm_MidLarge",
    "P2_20cm_All",
    "P3_30cm_BJ",
    "P4a_20cm_Top3Sec",
    "P4b_20cm_FinTechSemi",
]
TRIGS_MAIN = ["Trig_Pol11", "Trig_Surge"]
KEY_WINS = ("FULL_5Y", "IS_2123", "OOS_2426", "WF_2326", "Y2025_2026", "Y2026", "Y2026_H2")


def build_stock_pool_df(assets: dict, t0_list: list[str], pool_name: str, hold_mode: str, fee_rt: float = 0.0030) -> pd.DataFrame:
    rows = []
    for t0 in t0_list:
        pk = jl.pick_pool_stock(assets, t0, pool_name)
        if pk is None:
            continue
        tr = jl.resolve_stock_exit(assets, pk, hold_mode, fee_rt=fee_rt)
        if tr is not None:
            rows.append(tr)
    return pd.DataFrame(rows)


def summarize_standalone(assets: dict, df: pd.DataFrame) -> dict:
    """Compute standalone stats + matching-window CSI1000 (1x..4x) & ChiNext (1x, 4x) comparisons."""
    if df.empty:
        return {"n": 0}
    rets = df["net_ret"].to_numpy(float) * 100.0
    wins = rets[rets > 0]
    losses = rets[rets <= 0]
    plr = float(wins.mean() / abs(losses.mean())) if (len(wins) and len(losses) and abs(losses.mean()) > 1e-9) else (99.0 if len(wins) else 0.0)

    # Exact matching-window index comparison for EVERY trade
    m_1x, m_15x, m_2x, m_3x, m_4x, m_cyb1x, m_cyb4x = [], [], [], [], [], [], []
    dd_4x_list, im_mr_4x = [], []
    for r in df.itertuples(index=False):
        e1 = jl.eval_index_matching_window(assets, r.buy_date, r.exit_date, int(r.exit_hhmm), "csi1000", 1.0, 0.0010, 0.0)
        e15 = jl.eval_index_matching_window(assets, r.buy_date, r.exit_date, int(r.exit_hhmm), "csi1000", 1.5, 0.0010, 0.06)
        e2 = jl.eval_index_matching_window(assets, r.buy_date, r.exit_date, int(r.exit_hhmm), "csi1000", 2.0, 0.0010, 0.06)
        e3 = jl.eval_index_matching_window(assets, r.buy_date, r.exit_date, int(r.exit_hhmm), "csi1000", 3.0, 0.0005, 0.0)
        e4 = jl.eval_index_matching_window(assets, r.buy_date, r.exit_date, int(r.exit_hhmm), "csi1000", 4.0, 0.0005, 0.0)
        ec1 = jl.eval_index_matching_window(assets, r.buy_date, r.exit_date, int(r.exit_hhmm), "chinext", 1.0, 0.0010, 0.0)
        ec4 = jl.eval_index_matching_window(assets, r.buy_date, r.exit_date, int(r.exit_hhmm), "chinext", 4.0, 0.0005, 0.0)
        m_1x.append(e1["net_ret"])
        m_15x.append(e15["net_ret"])
        m_2x.append(e2["net_ret"])
        m_3x.append(e3["net_ret"])
        m_4x.append(e4["net_ret"])
        m_cyb1x.append(ec1["net_ret"])
        m_cyb4x.append(ec4["net_ret"])
        dd_4x_list.append(e4["worst_dd_L_pct"])
        im_mr_4x.append(e4["min_margin_ratio_pct"])

    m4_arr = np.array(m_4x, dtype=float)
    r_arr = df["net_ret"].to_numpy(float)
    return {
        "n": int(len(df)),
        "win_rate_pct": round(float((rets > 0).mean() * 100.0), 2),
        "mean_ret_pct": round(float(rets.mean()), 2),
        "med_ret_pct": round(float(np.median(rets)), 2),
        "plr": round(plr, 2),
        "comp_nav": round(float(np.prod(1.0 + r_arr)), 4),
        "worst_ret_pct": round(float(rets.min()), 2),
        "best_ret_pct": round(float(rets.max()), 2),
        "worst_dd_pct": round(float(df["worst_dd_pct"].min()), 2),
        "csi1000_1x_nav": round(float(np.prod(1.0 + np.array(m_1x))), 4),
        "csi1000_15x_nav": round(float(np.prod(1.0 + np.array(m_15x))), 4),
        "csi1000_2x_nav": round(float(np.prod(1.0 + np.array(m_2x))), 4),
        "csi1000_3x_nav": round(float(np.prod(1.0 + np.array(m_3x))), 4),
        "csi1000_4x_nav": round(float(np.prod(1.0 + m4_arr)), 4),
        "csi1000_4x_mean_pct": round(float(m4_arr.mean() * 100.0), 2),
        "csi1000_4x_wr_pct": round(float((m4_arr > 0).mean() * 100.0), 2),
        "csi1000_4x_worst_dd_pct": round(float(min(dd_4x_list)), 2),
        "csi1000_4x_min_im_mr_pct": round(float(min(im_mr_4x)), 2),
        "chinext_1x_nav": round(float(np.prod(1.0 + np.array(m_cyb1x))), 4),
        "chinext_4x_nav": round(float(np.prod(1.0 + np.array(m_cyb4x))), 4),
        "beat_csi1000_4x_rate_pct": round(float((r_arr > m4_arr).mean() * 100.0), 2),
    }


def eval_merged_run(
    tag: str,
    group: str,
    sim_res: dict,
    assets: dict,
    base_sim: dict,
    base_ev: dict,
    perm_n: int = 0,
) -> tuple[dict, dict, dict]:
    """Full D15 7-window + Dual-Scissors + Jiushi trade attribution & CSI1000-4x comparison."""
    c_v22 = assets["c_v22"]
    ev = v22.evaluate_d15_full(
        tag,
        group,
        sim_res,
        c_v22,
        ref_dr_wf=base_sim["dr_wf"],
        ref_dr_5y=base_sim["dr_5y"],
        perm_n=perm_n,
    )
    tr_new = sim_res["trades_df"]
    tr_base = base_sim["trades_df"]
    scis = v22.run_dual_scissors_and_diff(tag, tr_new, tr_base, ev, base_ev)

    # Explicit audit: did ANY of the 277 base trades get removed or modified?
    rem_v22 = [r for r in scis["diff_rows"] if r["diff_type"] == "REMOVED"]
    mod_v22 = [r for r in scis["diff_rows"] if r["diff_type"] == "MODIFIED"]
    j_tr = tr_new[tr_new["strategy"] == "jiushi"].copy() if not tr_new.empty else pd.DataFrame()

    # Build per-trade comparison vs CSI1000 (1x, 1.5x, 2x, 3x, 4x) & ChiNext (1x, 4x)
    j_details = []
    for r in j_tr.itertuples(index=False):
        eh = int(r.exit_hhmm)
        px_over_1000 = None
        px_over_cyb = None
        # If intraday preemption occurred (925 < eh < 1500), apply exact matching conservative min(open, close)
        if 925 < eh < 1500:
            dmp = assets["dmp_idx"]
            px_over_1000 = min(float(dmp.loc[r.exit_date, "csi1000_open"]), float(dmp.loc[r.exit_date, "csi1000_close"]))
            px_over_cyb = min(float(dmp.loc[r.exit_date, "chinext_open"]), float(dmp.loc[r.exit_date, "chinext_close"]))
        e1 = jl.eval_index_matching_window(assets, r.buy_date, r.exit_date, eh, "csi1000", 1.0, 0.0010, 0.0, px_over_1000)
        e15 = jl.eval_index_matching_window(assets, r.buy_date, r.exit_date, eh, "csi1000", 1.5, 0.0010, 0.06, px_over_1000)
        e2 = jl.eval_index_matching_window(assets, r.buy_date, r.exit_date, eh, "csi1000", 2.0, 0.0010, 0.06, px_over_1000)
        e3 = jl.eval_index_matching_window(assets, r.buy_date, r.exit_date, eh, "csi1000", 3.0, 0.0005, 0.0, px_over_1000)
        e4 = jl.eval_index_matching_window(assets, r.buy_date, r.exit_date, eh, "csi1000", 4.0, 0.0005, 0.0, px_over_1000)
        ec1 = jl.eval_index_matching_window(assets, r.buy_date, r.exit_date, eh, "chinext", 1.0, 0.0010, 0.0, px_over_cyb)
        ec4 = jl.eval_index_matching_window(assets, r.buy_date, r.exit_date, eh, "chinext", 4.0, 0.0005, 0.0, px_over_cyb)
        j_details.append({
            "t0": getattr(r, "t0", ""),
            "buy_date": r.buy_date,
            "exit_date": r.exit_date,
            "exit_hhmm": eh,
            "code": str(r.code),
            "name": str(r.name),
            "sw2": getattr(r, "sw2", ""),
            "ret_pct": round(float(r.net_ret) * 100.0, 2),
            "worst_dd_pct": getattr(r, "worst_dd_pct", None),
            "preempted_by": getattr(r, "preempted_by", None) if pd.notna(getattr(r, "preempted_by", None)) else None,
            "csi1000_1x_pct": round(e1["net_ret"] * 100.0, 2),
            "csi1000_15x_pct": round(e15["net_ret"] * 100.0, 2),
            "csi1000_2x_pct": round(e2["net_ret"] * 100.0, 2),
            "csi1000_3x_pct": round(e3["net_ret"] * 100.0, 2),
            "csi1000_4x_pct": round(e4["net_ret"] * 100.0, 2),
            "csi1000_4x_dd_pct": e4["worst_dd_L_pct"],
            "csi1000_4x_im_mr_pct": e4["min_margin_ratio_pct"],
            "chinext_1x_pct": round(ec1["net_ret"] * 100.0, 2),
            "chinext_4x_pct": round(ec4["net_ret"] * 100.0, 2),
        })

    w = ev["windows"]
    bw = base_ev["windows"]
    brief = {
        "tag": tag,
        "group": group,
        "n_total": w["FULL_5Y"]["n"],
        "n_jiushi": int(len(j_tr)),
        "n_swaps": int(len(sim_res["swaps"])),
        "n_removed_v22": int(len(rem_v22)),
        "n_modified_v22": int(len(mod_v22)),
        "removed_v22_list": [{"buy_date": r["buy_date"], "code": r["code"], "name": r["name"], "strat": r["strategy"], "ret_pct": r["base_ret_pct"]} for r in rem_v22],
        "nav_5y": w["FULL_5Y"]["nav"],
        "ex3_5y": w["FULL_5Y"]["ex_top3_nav"],
        "mdd_5y": w["FULL_5Y"]["daily_mdd_pct"],
        "sh_5y": w["FULL_5Y"]["daily_sharpe"],
        "nav_is": w["IS_2123"]["nav"],
        "nav_oos": w["OOS_2426"]["nav"],
        "ex3_oos": w["OOS_2426"]["ex_top3_nav"],
        "mdd_oos": w["OOS_2426"]["daily_mdd_pct"],
        "sh_oos": w["OOS_2426"]["daily_sharpe"],
        "nav_wf": w["WF_2326"]["nav"],
        "nav_2526": w["Y2025_2026"]["nav"],
        "nav_2026": w["Y2026"]["nav"],
        "nav_26h2": w["Y2026_H2"]["nav"],
        "mult_5y": round(w["FULL_5Y"]["nav"] / bw["FULL_5Y"]["nav"], 4),
        "mult_is": round(w["IS_2123"]["nav"] / bw["IS_2123"]["nav"], 4),
        "mult_oos": round(w["OOS_2426"]["nav"] / bw["OOS_2426"]["nav"], 4),
        "mult_wf": round(w["WF_2326"]["nav"] / bw["WF_2326"]["nav"], 4),
        "mult_2526": round(w["Y2025_2026"]["nav"] / bw["Y2025_2026"]["nav"], 4),
        "mult_2026": round(w["Y2026"]["nav"] / bw["Y2026"]["nav"], 4),
        "beats_all_6_wins": (
            w["FULL_5Y"]["nav"] > bw["FULL_5Y"]["nav"]
            and w["IS_2123"]["nav"] > bw["IS_2123"]["nav"]
            and w["OOS_2426"]["nav"] > bw["OOS_2426"]["nav"]
            and w["WF_2326"]["nav"] > bw["WF_2326"]["nav"]
            and w["Y2025_2026"]["nav"] > bw["Y2025_2026"]["nav"]
            and w["Y2026"]["nav"] > bw["Y2026"]["nav"]
        ),
        "paired_t_wf": ev.get("paired_vs_ref_wf", {}).get("paired_t"),
        "paired_p1_wf": ev.get("paired_vs_ref_wf", {}).get("paired_perm_p_1sided"),
        "paired_t_5y": ev.get("paired_vs_ref_5y", {}).get("paired_t"),
        "paired_p1_5y": ev.get("paired_vs_ref_5y", {}).get("paired_perm_p_1sided"),
        "scis_5y_ex_both": scis["cf_5y"]["mult_ex_both"],
        "scis_wf_ex_both": scis["cf_wf"]["mult_ex_both"],
        "j_trades": j_details,
        "swaps": sim_res["swaps"],
    }
    return brief, ev, scis


def fmt_nav(v: float) -> str:
    if v >= 1e8:
        return f"{v / 1e8:.2f}亿"
    if v >= 1e4:
        return f"{v:,.0f}"
    return f"{v:,.2f}"


def main():
    t0 = time.time()
    print("[Step2] Loading V22.0 + NF + Index assets...", flush=True)
    assets = jl.load_all_assets()
    trigs = jl.get_triggers(assets)
    for tk, tv in trigs.items():
        print(f"  {tk}: {len(tv)} dates -> {tv}", flush=True)

    # 1. Exact V22.0 Champion Baseline across 030 / 050 / 080
    print("[Step2] Verifying 277-trade V22.0 Champion Baseline...", flush=True)
    base_sims, base_evs = {}, {}
    champ = assets["champ"]
    for fm in ("030", "050", "080"):
        sr = jl.run_v22_merged_jiushi(assets, pd.DataFrame(), merge_mode="EmptyFill_Last", v22_fee_mode=fm)
        if fm == "030":
            tr = sr["trades_df"]
            assert len(tr) == len(champ) == 277, f"len {len(tr)} != 277"
            assert list(zip(tr["buy_date"], tr["code"].astype(str).str.zfill(6), tr["strategy"])) == list(
                zip(champ["buy_date"], champ["code6"], champ["strategy"])
            )
            assert np.max(np.abs(tr["net_ret"].to_numpy(float) - champ["net_ret"].to_numpy(float))) < 1e-12
        base_sims[fm] = sr
        base_evs[fm] = v22.evaluate_d15_full(f"Base_V22_{fm}", "BASE", sr, assets["c_v22"], perm_n=(1000 if fm == "030" else 0))

    b30 = base_evs["030"]
    print(
        f"  [VERIFIED 277/277] 5Y={fmt_nav(b30['windows']['FULL_5Y']['nav'])} | "
        f"IS={b30['windows']['IS_2123']['nav']:,.2f} | OOS={b30['windows']['OOS_2426']['nav']:,.2f} | "
        f"WF={b30['windows']['WF_2326']['nav']:,.2f} | Y25_26={b30['windows']['Y2025_2026']['nav']:,.2f} | "
        f"Y2026={b30['windows']['Y2026']['nav']:.2f} | MDD=-{b30['windows']['FULL_5Y']['daily_mdd_pct']}%",
        flush=True,
    )

    # 2. Standalone Diagnostics: All Triggers x All Pools x All Hold Modes
    print("[Step2] Running Standalone Jiushi Matrix + CSI1000 1x..4x Comparisons...", flush=True)
    standalone_rows = []
    standalone_trades_dump = {}
    hold_modes_sa = ["Hold_1d_Open", "Hold_1d_Close", "Hold_2d_Open", "Hold_3d_Close", "Hold_5d_Close", "Hold_Break3", "Hold_Break5"]
    for tname in ["Trig_Pol11", "Trig_Surge", "Trig_Union"]:
        t0s = trigs[tname]
        for pname in POOLS_5:
            for hm in hold_modes_sa:
                df_j = build_stock_pool_df(assets, t0s, pname, hm, fee_rt=0.0030)
                st = summarize_standalone(assets, df_j)
                standalone_rows.append({"trigger": tname, "pool": pname, "hold_mode": hm, **st})
                if hm in ("Hold_1d_Close", "Hold_2d_Open", "Hold_5d_Close", "Hold_Break5"):
                    standalone_trades_dump[f"{tname}__{pname}__{hm}"] = df_j.drop(columns=["mtm_use"], errors="ignore").to_dict("records")

    # 3. Merged V22.0 Single-Slot Experiments
    print("[Step2] Running V22.0 Merged Experiments (EmptyFill vs Preempt_V22 + Index 1x..4x)...", flush=True)
    merged_briefs = []
    merged_evals = {"Base_V22_030": b30, "Base_V22_050": base_evs["050"], "Base_V22_080": base_evs["080"]}
    merged_sims = {}

    def _run_merge(tag: str, group: str, df_j: pd.DataFrame, merge_mode: str, v22_fm: str = "030", st_fee: float = 0.0030, perm_n: int = 0, **kw):
        sr = jl.run_v22_merged_jiushi(assets, df_j, merge_mode=merge_mode, v22_fee_mode=v22_fm, stock_fee_rt=st_fee, **kw)
        br, ev, _ = eval_merged_run(tag, group, sr, assets, base_sims[v22_fm], base_evs[v22_fm], perm_n=perm_n)
        merged_briefs.append(br)
        merged_evals[tag] = ev
        merged_sims[tag] = sr
        return br, sr

    # Group A: EmptyFill_Last (Priority 8, NO preemption -> exposes crowding!)
    for tname in TRIGS_MAIN:
        t0s = trigs[tname]
        for pname in POOLS_5:
            for hm in ("Hold_1d_Close", "Hold_2d_Open", "Hold_Break3", "Hold_Break5"):
                df_j = build_stock_pool_df(assets, t0s, pname, hm, fee_rt=0.0030)
                _run_merge(f"EF__{tname}__{pname}__{hm}", "EmptyFill_Last", df_j, "EmptyFill_Last", perm_n=0)

    # Group B: Preempt_V22 (Priority 8 at T+1 entry, yields IMMEDIATELY from T+2 if V22 fires -> 0 crowding!)
    for tname in ["Trig_Pol11", "Trig_Surge", "Trig_Union"]:
        t0s = trigs[tname]
        for pname in POOLS_5:
            for hm in ("Hold_3d_Close", "Hold_5d_Close", "Hold_Break5"):
                df_j = build_stock_pool_df(assets, t0s, pname, hm, fee_rt=0.0030)
                _run_merge(f"PR__{tname}__{pname}__{hm}", "Preempt_V22", df_j, "Preempt_V22", perm_n=0)

    # Group C: Index Leveraged Benchmarks inside V22.0 Preempt_V22 & EmptyFill
    idx_specs = [
        ("CSI1000_1x", "csi1000", 1.0, 0.0010, 0.0),
        ("CSI1000_15x", "csi1000", 1.5, 0.0010, 0.06),
        ("CSI1000_2x", "csi1000", 2.0, 0.0010, 0.06),
        ("CSI1000_3x_IM", "csi1000", 3.0, 0.0005, 0.0),
        ("CSI1000_4x_IM", "csi1000", 4.0, 0.0005, 0.0),
        ("ChiNext_1x", "chinext", 1.0, 0.0010, 0.0),
        ("ChiNext_2x", "chinext", 2.0, 0.0010, 0.06),
        ("ChiNext_4x_Fut", "chinext", 4.0, 0.0005, 0.0),
    ]
    for tname in ["Trig_Pol11", "Trig_Surge", "Trig_Union"]:
        t0s = trigs[tname]
        for lbl, ipfx, lev, fee_i, r_int in idx_specs:
            for hm in ("Hold_3d_Close", "Hold_5d_Close"):
                df_idx = jl.build_index_jiushi_pool(assets, t0s, hm, ipfx, lev, fee_i, r_int)
                _run_merge(f"PR__{tname}__{lbl}__{hm}", "Preempt_V22_Index", df_idx, "Preempt_V22", perm_n=0)

    # Group D: Stress Tests (50bps, 80bps, 30bps preemption friction, bypass_ut_on_entry) on key configs
    stress_targets = [
        ("Trig_Surge", "P3_30cm_BJ", "Hold_5d_Close"),
        ("Trig_Surge", "P1_20cm_MidLarge", "Hold_5d_Close"),
        ("Trig_Surge", "P2_20cm_All", "Hold_5d_Close"),
        ("Trig_Surge", "P4b_20cm_FinTechSemi", "Hold_5d_Close"),
        ("Trig_Pol11", "P3_30cm_BJ", "Hold_5d_Close"),
        ("Trig_Pol11", "P1_20cm_MidLarge", "Hold_5d_Close"),
        ("Trig_Pol11", "P4b_20cm_FinTechSemi", "Hold_5d_Close"),
        ("Trig_Union", "P3_30cm_BJ", "Hold_5d_Close"),
        ("Trig_Union", "P1_20cm_MidLarge", "Hold_5d_Close"),
    ]
    for tname, pname, hm in stress_targets:
        t0s = trigs[tname]
        for fm_lbl, fv in [("050", 0.0050), ("080", 0.0080)]:
            df_s = build_stock_pool_df(assets, t0s, pname, hm, fee_rt=fv)
            _run_merge(f"STRESS_{fm_lbl}__PR__{tname}__{pname}__{hm}", f"Stress_{fm_lbl}", df_s, "Preempt_V22", v22_fm=fm_lbl, st_fee=fv)
        df_b = build_stock_pool_df(assets, t0s, pname, hm, fee_rt=0.0030)
        _run_merge(f"FRIC30__PR__{tname}__{pname}__{hm}", "Stress_PreemptFric30", df_b, "Preempt_V22", preempt_friction_bps=30.0)
        _run_merge(f"BYPUT__PR__{tname}__{pname}__{hm}", "Stress_BypassUt", df_b, "Preempt_V22", bypass_ut_on_entry=True)

    # Head-to-head paired permutation: Top stock merges vs CSI1000_4x_IM merge!
    h2h_tests = []
    for tname in ["Trig_Pol11", "Trig_Surge", "Trig_Union"]:
        ref_4x = merged_sims.get(f"PR__{tname}__CSI1000_4x_IM__Hold_5d_Close")
        if ref_4x is None:
            continue
        for pname in POOLS_5:
            sr_stk = merged_sims.get(f"PR__{tname}__{pname}__Hold_5d_Close")
            if sr_stk is None:
                continue
            p_wf = v22.paired_perm_test(sr_stk["dr_wf"], ref_4x["dr_wf"], n_perm=1000)
            p_5y = v22.paired_perm_test(sr_stk["dr_5y"], ref_4x["dr_5y"], n_perm=1000)
            h2h_tests.append({
                "trigger": tname,
                "pool": pname,
                "vs": "CSI1000_4x_IM",
                "paired_t_5y": p_5y["paired_t"],
                "paired_p1_5y": p_5y["paired_perm_p_1sided"],
                "paired_t_wf": p_wf["paired_t"],
                "paired_p1_wf": p_wf["paired_perm_p_1sided"],
            })

    # Write JSON + Markdown report
    out_json = {
        "meta": {"elapsed_sec": round(time.time() - t0, 2), "triggers": trigs},
        "base_v22": {k: v22.sanitize_json(v) for k, v in base_evs.items()},
        "standalone_summary": v22.sanitize_json(standalone_rows),
        "standalone_trades_sample": v22.sanitize_json(standalone_trades_dump),
        "merged_briefs": v22.sanitize_json(merged_briefs),
        "head_to_head_vs_csi1000_4x": v22.sanitize_json(h2h_tests),
    }
    json_path = os.path.join(REP_DIR, "step2_jiushi_v22_merge.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, ensure_ascii=False, indent=2)

    # Generate concise, data-dense Markdown report
    md = [
        "# 《救市》第 8 策略接入 V22.0 单仓引擎 + 中证 1000 4.0x IM 对决实证报告",
        "",
        "## 1. V22.0 277 笔冠军基线复现（100% 一致）",
        f"- FULL_5Y: NAV={fmt_nav(b30['windows']['FULL_5Y']['nav'])}, MDD=-{b30['windows']['FULL_5Y']['daily_mdd_pct']}%, Sharpe={b30['windows']['FULL_5Y']['daily_sharpe']}, ExTop3={fmt_nav(b30['windows']['FULL_5Y']['ex_top3_nav'])}",
        f"- IS_2123={b30['windows']['IS_2123']['nav']:,.2f} | OOS_2426={b30['windows']['OOS_2426']['nav']:,.2f} | WF_2326={b30['windows']['WF_2326']['nav']:,.2f} | Y25_26={b30['windows']['Y2025_2026']['nav']:,.2f} | Y2026={b30['windows']['Y2026']['nav']:.2f} | H2={b30['windows']['Y2026_H2']['nav']:.2f}",
        "",
        "## 2. 合并单仓全矩阵对比（EmptyFill_Last vs Preempt_V22 vs CSI1000 4.0x IM）",
        "| Tag | Group | nJ | Crowded | 5Y_NAV (Mult) | IS_2123 | OOS_2426 (Mult) | WF_2326 | Y25_26 | Y2026 | MDD% | Ex3_5Y |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| Base_V22_030 | BASE | 0 | 0 | {fmt_nav(b30['windows']['FULL_5Y']['nav'])} (1.00x) | {b30['windows']['IS_2123']['nav']:,.1f} | {b30['windows']['OOS_2426']['nav']:,.1f} (1.00x) | {b30['windows']['WF_2326']['nav']:,.1f} | {b30['windows']['Y2025_2026']['nav']:,.1f} | {b30['windows']['Y2026']['nav']:.2f} | -{b30['windows']['FULL_5Y']['daily_mdd_pct']}% | {fmt_nav(b30['windows']['FULL_5Y']['ex_top3_nav'])} |",
    ]
    for br in merged_briefs:
        if br["group"] in ("EmptyFill_Last", "Preempt_V22", "Preempt_V22_Index"):
            md.append(
                f"| {br['tag']} | {br['group']} | {br['n_jiushi']} | {br['n_removed_v22']} | "
                f"{fmt_nav(br['nav_5y'])} ({br['mult_5y']:.3f}x) | {br['nav_is']:,.1f} | "
                f"{br['nav_oos']:,.1f} ({br['mult_oos']:.3f}x) | {br['nav_wf']:,.1f} | "
                f"{br['nav_2526']:,.1f} | {br['nav_2026']:.2f} | -{br['mdd_5y']}% | {fmt_nav(br['ex3_5y'])} |"
            )

    md.extend([
        "",
        "## 3. 逐笔交易与中证 1000 (1x / 1.5x / 2x / 3x / 4x IM) 同期硬核对比",
    ])
    for br in merged_briefs:
        if br["group"] in ("Preempt_V22", "Preempt_V22_Index") and br["n_jiushi"] > 0 and br["tag"].endswith("Hold_5d_Close"):
            if "CSI1000_15x" in br["tag"] or "CSI1000_2x" in br["tag"] or "CSI1000_3x" in br["tag"] or "ChiNext_2x" in br["tag"]:
                continue
            md.append(f"\n### {br['tag']} (n={br['n_jiushi']}, crowded={br['n_removed_v22']}, swaps={br['n_swaps']})")
            md.append("| T0 | BuyDate | ExitDate | Code | Name | StockRet% | StkDD% | PreemptBy | 1000_1x% | 1000_2x% | 1000_4x% | 4x_DD% | 4x_IM_MR% | CYB_4x% |")
            md.append("|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|")
            for t in br["j_trades"]:
                md.append(
                    f"| {t['t0']} | {t['buy_date']} | {t['exit_date']}@{t['exit_hhmm']} | {t['code']} | {t['name']} | "
                    f"{t['ret_pct']:+.2f}% | {t['worst_dd_pct']}% | {t['preempted_by'] or '-'} | "
                    f"{t['csi1000_1x_pct']:+.2f}% | {t['csi1000_2x_pct']:+.2f}% | {t['csi1000_4x_pct']:+.2f}% | "
                    f"{t['csi1000_4x_dd_pct']}% | {t['csi1000_4x_im_mr_pct']}% | {t['chinext_4x_pct']:+.2f}% |"
                )

    md.extend(["", "## 4. 滑点与执行摩擦压测（50bps / 80bps / Preempt30bps / BypassUt）", "| Tag | Group | nJ | 5Y_Mult_vs_SameFeeBase | OOS_Mult | WF_Mult |", "|---|---|---:|---:|---:|---:|"])
    for br in merged_briefs:
        if br["group"].startswith("Stress_"):
            md.append(f"| {br['tag']} | {br['group']} | {br['n_jiushi']} | {br['mult_5y']:.4f}x | {br['mult_oos']:.4f}x | {br['mult_wf']:.4f}x |")

    md_path = os.path.join(REP_DIR, "step2_jiushi_v22_merge.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"[Step2] DONE in {time.time() - t0:.1f}s -> {json_path} & {md_path}", flush=True)


if __name__ == "__main__":
    main()
