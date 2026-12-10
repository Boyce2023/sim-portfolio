#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_ablate_7_kol_filters.py — Single-rule ablation of 7 KOL filters on s_5ban, s_high, and s_abn12 (2021-2026.12.09)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_tgb30_grand_distill_20261210/astock_track/wave_a2_highboard"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import lib_factors_pit as lfp  # noqa: E402
import step1_reconstruct_baselines as s1b  # noqa: E402

WINDOWS = [
    ("21_24", "2021-01-04", "2024-12-31"),
    ("2025", "2025-01-01", "2025-12-31"),
    ("26H1", "2026-01-01", "2026-06-30"),
    ("26H2", "2026-07-01", "2026-12-09"),
    ("5Y", "2021-01-04", "2026-12-09"),
]


def run_single_slot(cands: pd.DataFrame, cal: list[str], hs_map: dict[str, float]) -> dict[str, Any]:
    """Causal single-slot simulation over cal with 80bps & 30bps NAV tie-out assertions."""
    d2i = {d: i for i, d in enumerate(cal)}
    T = len(cal)
    c300 = np.zeros(T, dtype=np.float64)
    for i in range(1, T):
        p0, p1 = hs_map.get(cal[i - 1], 0.0), hs_map.get(cal[i], 0.0)
        if p0 > 0 and p1 > 0:
            c300[i] = p1 / p0 - 1.0

    by_dt: dict[str, list[dict[str, Any]]] = {}
    for rec in cands.to_dict("records"):
        by_dt.setdefault(str(rec["buy_date"])[:10], []).append(rec)

    taken, waits = [], []
    cur_ed, cur_eh = "", 0
    for dt in cal:
        c_list = by_dt.get(dt, [])
        elig = [r for r in c_list if (not cur_ed) or (dt > cur_ed) or (dt == cur_ed and int(r["buy_hhmm"]) > cur_eh)]
        if not elig:
            continue
        elig.sort(key=lambda r: (-float(r["score"]), int(r["buy_hhmm"]), -float(r.get("tie_amt_bps", 0.0)), str(r["code6"])))
        ch = elig[0]
        if bool(ch.get("is_untrig", False)):
            waits.append(ch)
            cur_ed, cur_eh = str(ch["exit_date"])[:10], int(ch["exit_hhmm"])
            continue
        m80 = ch["mtm_080"] if isinstance(ch["mtm_080"], list) else json.loads(ch["mtm_080"])
        m30 = ch["mtm_030"] if isinstance(ch["mtm_030"], list) else json.loads(ch["mtm_030"])
        s80 = [(d2i[str(ds)[:10]], float(m)) for ds, m in m80 if str(ds)[:10] in d2i]
        s30 = [(d2i[str(ds)[:10]], float(m)) for ds, m in m30 if str(ds)[:10] in d2i]
        ed_s = str(ch["exit_date"])[:10]
        if ed_s > cal[-1]:
            ed_s = cal[-1]
            nr80 = float(np.prod([m for _, m in s80]) - 1.0) if s80 else 0.0
            nr30 = float(np.prod([m for _, m in s30]) - 1.0) if s30 else 0.0
        else:
            nr80 = float(ch["net_ret_080"])
            nr30 = float(ch["net_ret_030"])
        taken.append({
            "buy_date": dt, "exit_date": ed_s, "exit_hhmm": int(ch["exit_hhmm"]),
            "code6": str(ch["code6"]).zfill(6), "name": str(ch["name"]),
            "net_ret_080": nr80, "net_ret_030": nr30, "s80": s80, "s30": s30,
        })
        cur_ed, cur_eh = ed_s, int(ch["exit_hhmm"])

    dm80, dm30 = np.ones(T, dtype=np.float64), np.ones(T, dtype=np.float64)
    for rec in taken:
        for it, m in rec["s80"]:
            dm80[it] *= m
        for it, m in rec["s30"]:
            dm30[it] *= m
    dr80, dr30 = dm80 - 1.0, dm30 - 1.0
    tdf = pd.DataFrame([{k: v for k, v in r.items() if k not in ("s80", "s30")} for r in taken])
    if not tdf.empty:
        assert abs(float(np.prod(1.0 + dr80)) - float(np.prod(1.0 + tdf["net_ret_080"].to_numpy(float)))) < 1e-4
    return {"cal": np.array(cal, dtype="<U10"), "dr80": dr80, "dr30": dr30, "c300": c300, "tdf": tdf}


def calc_win_metrics(res: dict[str, Any], lo: str, hi: str) -> dict[str, Any]:
    cal = res["cal"]
    m = (cal >= lo) & (cal <= hi)
    d8, d3, c3 = res["dr80"][m], res["dr30"][m], res["c300"][m]
    if len(d8) == 0:
        return {"n": 0, "nav80x": 1.0, "nav30x": 1.0, "c300x": 1.0, "ex300x": 1.0, "mdd80%": 0.0, "wr%": 0.0, "avg80%": 0.0, "bl7%": 0.0, "exTop3_80x": 1.0}
    nav8 = np.cumprod(1.0 + d8)
    nav3 = np.cumprod(1.0 + d3)
    n8x, n3x = float(nav8[-1]), float(nav3[-1])
    c3x = float(np.prod(1.0 + c3))
    pk = np.maximum.accumulate(np.concatenate([[1.0], nav8]))[1:]
    mdd = float(np.min(nav8 / pk - 1.0) * 100.0)
    tdf = res["tdf"]
    ts = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)] if not tdf.empty else tdf
    if ts.empty:
        return {"n": 0, "nav80x": round(n8x, 2), "nav30x": round(n3x, 2), "c300x": round(c3x, 4),
                "ex300x": round(n8x / max(c3x, 1e-9), 2), "mdd80%": round(mdd, 2),
                "wr%": 0.0, "avg80%": 0.0, "bl7%": 0.0, "exTop3_80x": 1.0}
    r8 = ts["net_ret_080"].to_numpy(float)
    ex3 = float(np.prod(1.0 + np.sort(r8)[:-3])) if len(r8) > 3 else 1.0
    return {
        "n": int(len(r8)), "nav80x": round(n8x, 2), "nav30x": round(n3x, 2), "c300x": round(c3x, 4),
        "ex300x": round(n8x / max(c3x, 1e-9), 2), "mdd80%": round(mdd, 2),
        "wr%": round(float((r8 > 0).mean() * 100.0), 1), "avg80%": round(float(r8.mean() * 100.0), 2),
        "bl7%": round(float((r8 <= -0.07).mean() * 100.0), 1), "exTop3_80x": round(ex3, 2),
    }


def make_filter_specs() -> list[tuple[str, str, Callable[[pd.DataFrame], pd.Series]]]:
    """Return (filter_id, description, veto_mask_fn) where True = DROP/VETO."""
    return [
        ("00_BASE", "Baseline without KOL filter", lambda d: pd.Series(False, index=d.index)),
        # F004
        ("F004_veto_soft3", "Drop T-1 10d100% soft breach (0..+3%]", lambda d: d["t1_abn10_soft"].fillna(0.0) >= 1.0),
        ("F004_veto_soft2", "Drop T-1 10d100% soft breach (0..+2%]", lambda d: d["t1_abn10_soft2"].fillna(0.0) >= 1.0),
        ("F004_veto_near2", "Drop T-1 near-breach space (0..2%]", lambda d: d["t1_abn10_near2"].fillna(0.0) >= 1.0),
        ("F004_veto_near5", "Drop T-1 near-breach space (0..5%]", lambda d: d["t1_abn10_near5"].fillna(0.0) >= 1.0),
        ("F004_veto_breach_le5", "Drop breach (0..+5%], keep >+5% strong pierce", lambda d: (d["t1_abn10_over"] > 0.0) & (d["t1_abn10_over"] <= 0.05)),
        # F005
        ("F005_veto_nuke_any", "Drop T-1 same-theme (KPL20+SW2) TDB/YiZi-DT", lambda d: d["t1_theme_nuke_any"].fillna(0.0) >= 1.0),
        ("F005_veto_nuke_kpl20", "Drop T-1 pure KPL20d same-theme nuke", lambda d: d["t1_theme_nuke_kpl20"].fillna(0.0) >= 1.0),
        ("F005_veto_nuke_kpl5", "Drop T-1 pure KPL5d hot-theme nuke", lambda d: d["t1_theme_nuke_kpl5"].fillna(0.0) >= 1.0),
        ("F005_veto_nuke_tdb", "Drop T-1 same-theme TianDiBan", lambda d: d["t1_theme_nuke_tdb"].fillna(0.0) >= 1.0),
        ("F005_veto_nuke_yzdt", "Drop T-1 same-theme YiZi-DT", lambda d: d["t1_theme_nuke_yzdt"].fillna(0.0) >= 1.0),
        # F006
        ("F006_veto_late1430", "Drop T-1 ZT first seal >=14:30", lambda d: d["t1_late_seal_1430"].fillna(0.0) >= 1.0),
        ("F006_veto_late1400", "Drop T-1 ZT first seal >=14:00", lambda d: d["t1_late_seal_1400"].fillna(0.0) >= 1.0),
        ("F006_veto_late_reopen", "Drop T-1 ZT seal >=14:00 & reopen>=1", lambda d: d["t1_late_reopen"].fillna(0.0) >= 1.0),
        # F007
        ("F007_veto_bad_matrix", "Drop anti-idx trapped OR res-betray", lambda d: d["f007_bad_matrix"].fillna(0.0) >= 1.0),
        ("F007_veto_anti_trapped", "Drop T-1 anti-idx ZT & T0 idx open>=+0.3%", lambda d: d["f007_anti_idx_trapped"].fillna(0.0) >= 1.0),
        ("F007_veto_res_betray", "Drop T-1 idx res & T0 idx>=0.3% stock<-1%", lambda d: d["f007_idx_res_betray"].fillna(0.0) >= 1.0),
        ("F007_only_anti_cont", "Keep ONLY anti-idx & T0 idx open<=-0.3%", lambda d: d["f007_anti_idx_cont"].fillna(0.0) < 1.0),
        # F009
        ("F009_veto_trapped_below", "Drop T-1 streak <= prev20d_cap - 2", lambda d: d["is_trapped_below_cap"].fillna(0.0) >= 1.0),
        ("F009_only_break_cap", "Keep ONLY T-1 ZT streak >= prev20d_cap", lambda d: d["is_break_20d_cap"].fillna(0.0) < 1.0),
        ("F009_only_break_or_near", "Keep ONLY T-1 ZT streak >= cap - 1", lambda d: (d["is_break_20d_cap"].fillna(0.0) < 1.0) & (d["is_near_20d_cap"].fillna(0.0) < 1.0)),
        ("F009_adapt_max20_ge_cap_m1", "Keep ONLY max_streak_20d >= cap - 1", lambda d: d["f009_max20_ge_cap_m1"].fillna(0.0) < 1.0),
        # F011
        ("F011_veto_suppressed", "Drop T-1 suppressed theme follower", lambda d: d["suppressed_follower"].fillna(0.0) >= 1.0),
        ("F011_veto_isolated", "Drop T-1 isolated sole ZT (cnt<=1)", lambda d: d["isolated_no_followup"].fillna(0.0) >= 1.0),
        ("F011_veto_flaw", "Drop T-1 theme flaw (suppressed | isolated)", lambda d: d["f011_theme_flaw"].fillna(0.0) >= 1.0),
        ("F011_only_sole_leader", "Keep ONLY theme sole leader with echo", lambda d: d["is_theme_sole_leader_with_echo"].fillna(0.0) < 1.0),
        # F015
        ("F015_veto_overheat6", "Drop T-1 diverge + T0 open > +6%", lambda d: d["div_overheat_gt6"].fillna(0.0) >= 1.0),
        ("F015_veto_div_lowopen", "Drop T-1 diverge + T0 open < 0%", lambda d: d["f015_div_low_open"].fillna(0.0) >= 1.0),
        ("F015_veto_div_gt35", "Drop T-1 diverge + T0 open > +3.5%", lambda d: (d["t1_diverge"].fillna(0.0) >= 1.0) & (d["open_ret"] > 0.035)),
        ("F015_only_wts_open", "Keep ONLY diverge weak-to-strong [0,+3.5%]", lambda d: d["div_wts_open"].fillna(0.0) < 1.0),
    ]


def _slice_stats(df: pd.DataFrame, lo: str, hi: str) -> dict[str, Any]:
    sub = df[(df["buy_date"] >= lo) & (df["buy_date"] <= hi) & (~df["is_untrig"].fillna(False))]
    if sub.empty:
        return {"n": 0, "wr%": 0.0, "avg80%": 0.0, "avg30%": 0.0, "bl7%": 0.0}
    r8 = sub["net_ret_080"].to_numpy(float)
    r3 = sub["net_ret_030"].to_numpy(float)
    return {
        "n": int(len(r8)),
        "wr%": round(float((r8 > 0).mean() * 100.0), 1),
        "avg80%": round(float(r8.mean() * 100.0), 2),
        "avg30%": round(float(r3.mean() * 100.0), 2),
        "bl7%": round(float((r8 <= -0.07).mean() * 100.0), 1),
    }


def run_ablation() -> None:
    t0 = time.time()
    fac = lfp.build_or_load_kol7_factors(force=False)
    fac_cols = [c for c in fac.columns if c not in ("mkt", "is_st", "listed_days", "open", "high", "low", "close",
                                                      "pre_close", "adj_close", "qfq_factor", "ret", "amt_yi",
                                                      "turn_pct", "real_free_mcap_yi", "is_zt", "is_yizi", "is_dt",
                                                      "streak", "zt_cnt_20d")]
    fac_sub = fac[fac_cols].rename(columns={"date": "buy_date"}).drop_duplicates(["buy_date", "code6"])
    fac_sig = fac[["date", "code6", "t1_late_seal_1430", "t1_late_seal_1400", "is_break_20d_cap",
                   "is_near_20d_cap", "suppressed_follower", "isolated_no_followup", "f011_theme_flaw"]].rename(
        columns={
            "date": "sig_date",
            "t1_late_seal_1430": "d0_late_seal_1430",
            "t1_late_seal_1400": "d0_late_seal_1400",
            "is_break_20d_cap": "d0_break_20d_cap",
            "is_near_20d_cap": "d0_near_20d_cap",
            "suppressed_follower": "d0_suppressed",
            "isolated_no_followup": "d0_isolated",
            "f011_theme_flaw": "d0_theme_flaw",
        }
    ).drop_duplicates(["sig_date", "code6"])

    bundle = s1b.build_all_baselines(force=False)
    cal, hs_map = bundle["cal"], bundle["hs_map"]
    specs = make_filter_specs() + [
        ("D0_F006_veto_late1430", "[D0] Drop D0 peak ZT first seal >=14:30", lambda d: d["d0_late_seal_1430"].fillna(0.0) >= 1.0),
        ("D0_F006_veto_late1400", "[D0] Drop D0 peak ZT first seal >=14:00", lambda d: d["d0_late_seal_1400"].fillna(0.0) >= 1.0),
        ("D0_F009_only_break_or_near", "[D0] Keep ONLY D0 streak >= cap-1", lambda d: (d["d0_break_20d_cap"].fillna(0.0) < 1.0) & (d["d0_near_20d_cap"].fillna(0.0) < 1.0)),
        ("D0_F011_veto_flaw", "[D0] Drop D0 theme flaw (suppressed | isolated)", lambda d: d["d0_theme_flaw"].fillna(0.0) >= 1.0),
    ]

    target_pools = [
        "s_5ban_active_sw", "s_5ban_sz_nosw", "s_5ban_wide_clean", "s_5ban_wide_raw",
        "s_high_active", "s_high_nocb", "s_high_wide",
        "s_abn12_s3", "s_abn12_s4",
    ]
    rows: list[dict[str, Any]] = []
    for pnm in target_pools:
        pdf = bundle["pools"][pnm].copy()
        drop_dups = [c for c in fac_sub.columns if c in pdf.columns and c not in ("buy_date", "code6")]
        if drop_dups:
            pdf = pdf.drop(columns=drop_dups)
        merged = pdf.merge(fac_sub, on=["buy_date", "code6"], how="left")
        merged = merged.merge(fac_sig, on=["sig_date", "code6"], how="left")
        base_res = run_single_slot(merged, cal, hs_map)
        base_keys = {(r.buy_date, r.code6): float(r.net_ret_080) for r in base_res["tdf"].itertuples(index=False)}

        for fid, fdesc, veto_fn in specs:
            vmask = veto_fn(merged).fillna(False).to_numpy(bool)
            veto_df = merged[vmask]
            kept_df = merged[~vmask]
            res = base_res if fid == "00_BASE" else run_single_slot(kept_df, cal, hs_map)
            cur_keys = {(r.buy_date, r.code6): float(r.net_ret_080) for r in res["tdf"].itertuples(index=False)}
            dr_keys = sorted(set(base_keys) - set(cur_keys))
            ad_keys = sorted(set(cur_keys) - set(base_keys))

            dr_rets = np.array([base_keys[k] for k in dr_keys], dtype=float) if dr_keys else np.array([])
            ad_rets = np.array([cur_keys[k] for k in ad_keys], dtype=float) if ad_keys else np.array([])

            row: dict[str, Any] = {
                "pool": pnm, "filter": fid, "desc": fdesc,
                "pool_base_n": int((~merged["is_untrig"].fillna(False)).sum()),
                "pool_veto_n": int((~veto_df["is_untrig"].fillna(False)).sum()),
                "slot_drop_n": len(dr_keys),
                "slot_add_n": len(ad_keys),
                "slot_drop_wr%": round(float((dr_rets > 0).mean() * 100.0), 1) if len(dr_rets) else np.nan,
                "slot_drop_avg80%": round(float(dr_rets.mean() * 100.0), 2) if len(dr_rets) else np.nan,
                "slot_drop_bl7%": round(float((dr_rets <= -0.07).mean() * 100.0), 1) if len(dr_rets) else np.nan,
                "slot_add_avg80%": round(float(ad_rets.mean() * 100.0), 2) if len(ad_rets) else np.nan,
            }
            vp_5y = _slice_stats(veto_df, "2021-01-04", "2026-12-09")
            row["pool_veto_wr%"] = vp_5y["wr%"]
            row["pool_veto_avg80%"] = vp_5y["avg80%"]
            row["pool_veto_bl7%"] = vp_5y["bl7%"]
            for wn, lo, hi in WINDOWS:
                wm = calc_win_metrics(res, lo, hi)
                for k, v in wm.items():
                    row[f"{wn}_{k}"] = v
                vp_w = _slice_stats(veto_df, lo, hi)
                row[f"{wn}_pveto_n"] = vp_w["n"]
                row[f"{wn}_pveto_avg80%"] = vp_w["avg80%"]
            rows.append(row)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_DIR / "kol7_highboard_ablation.csv", index=False)
    print(f"[step2 DONE in {time.time() - t0:.1f}s] Saved kol7_highboard_ablation.csv ({len(out_df)} rows)", flush=True)


if __name__ == "__main__":
    run_ablation()
