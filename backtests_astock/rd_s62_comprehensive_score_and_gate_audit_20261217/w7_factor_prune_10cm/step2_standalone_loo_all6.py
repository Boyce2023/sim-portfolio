#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_standalone_loo_all6.py — Exact 80bps & 120bps LOO ablation across all 6 10cm strategies."""
from __future__ import annotations

import json, os, pickle, sys, time
from pathlib import Path
from typing import Any, Callable

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

CUR = Path(__file__).resolve().parent
CACHE = CUR / "_cache"
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
DECAY_DIR = SIM / "backtests_astock/rd_factor_decay_2026h2_20261214/ten_cm"
DECAY_CACHE = DECAY_DIR / "_cache"
RAW_1TO2_PKL = SIM / "backtests_astock/rd_old_leader_rotation_20261211/track2_existing_factor_antimasking/_cache/raw_1to2.pkl"
FG_DIR = SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/track2_high_fg_tier0"

for _p in (DECAY_DIR, FG_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _eval_engines as ee  # noqa: E402
import part2_fangong_boundary_slope as p2fg  # noqa: E402

WINDOWS = [
    ("IS", "2021-11-16", "2024-12-31"),
    ("OOS", "2025-01-01", "2026-12-03"),
    ("2025", "2025-01-01", "2025-12-31"),
    ("2026", "2026-01-01", "2026-12-03"),
    ("2026H2", "2026-07-01", "2026-12-03"),
    ("5Y", "2021-11-16", "2026-12-03"),
]


def _compute_mtm_80_120(taken: list[dict], cal: list[str]) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    T = len(cal)
    d2i = {d: i for i, d in enumerate(cal)}
    m80 = np.ones(T, dtype=np.float64)
    m120 = np.ones(T, dtype=np.float64)
    rows = []
    for r in taken:
        pairs = r["mtm_pairs_030"]
        if isinstance(pairs, str):
            pairs = json.loads(pairs)
        r30 = float(r["net_ret_030"])
        r80 = float(r["net_ret_080"])
        r120 = (1.0 + r80) * (1.0 - 0.0120) / (1.0 - 0.0080) - 1.0
        rat80 = (1.0 + r80) / max(1e-8, 1.0 + r30)
        rat120 = (1.0 + r120) / max(1e-8, 1.0 + r30)
        vp = [(d2i[str(ds)[:10]], float(mv)) for ds, mv in pairs if str(ds)[:10] in d2i]
        for ki, (ti, mv) in enumerate(vp):
            if ki == len(vp) - 1:
                m80[ti] *= (mv * rat80)
                m120[ti] *= (mv * rat120)
            else:
                m80[ti] *= mv
                m120[ti] *= mv
        rows.append({
            "dt": str(r["dt"])[:10], "c6": str(r["c6"]), "name": str(r.get("name", "")),
            "net_ret_030": r30, "net_ret_080": r80, "net_ret_120": r120,
            "_sc_use": float(r.get("_sc_use", 0.0)),
        })
    tdf = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["dt", "c6", "name", "net_ret_030", "net_ret_080", "net_ret_120", "_sc_use"])
    return m80 - 1.0, m120 - 1.0, tdf


def _slot_and_mtm_dual(rows: list[dict], strat: str, cal: list[str]) -> dict[str, Any]:
    if strat == "1to2":
        rows.sort(key=lambda r: (r["dt"], -(r["_sc_use"] + r.get("sv_off", 0.0)), r["c6"]))
    elif strat == "2to3":
        rows.sort(key=lambda r: (r["dt"], -r["_sc_use"], -float(r["open_pct"]), -float(r["plate_sz"]), r["c6"]))
    elif strat == "3to4":
        rows.sort(key=lambda r: (r["dt"], int(r["buy_hhmm"]), -(r["_sc_use"] * 10.0 + float(r.get("prio_tie", 0.0)) * 0.1), r["c6"]))
    elif strat == "shigh":
        rows.sort(key=lambda r: (r["dt"], -r["_sc_use"], int(r["buy_hhmm"]), -float(r.get("tie_amt_bps", 0.0)), r["c6"]))
    else:
        rows.sort(key=lambda r: (r["dt"], -r["_sc_use"], r["c6"]))

    taken, fdt, fhh, fop = [], "", 0, False
    for r in rows:
        bd, bh = r["dt"], int(r["buy_hhmm"])
        if strat == "1to2":
            can = (not fdt) or (bd > fdt) or (bd == fdt and fop)
        elif strat in ("2to3", "3to4"):
            can = (not fdt) or (bd > fdt) or (bd == fdt and bh > fhh)
        else:
            can = (not fdt) or (bd > fdt)
        if not can:
            continue
        if bool(r.get("is_untrig", False)):
            fdt, fhh, fop = r["exit_dt"], int(r["exit_hhmm"]), False
            continue
        taken.append(r)
        fdt, fhh, fop = r["exit_dt"], int(r["exit_hhmm"]), bool(r.get("exit_at_open", False))
    dr80, dr120, tdf = _compute_mtm_80_120(taken, cal)
    return {"dr80": dr80, "dr120": dr120, "tdf": tdf}


def _perf_win(tdf: pd.DataFrame, dr80: np.ndarray, dr120: np.ndarray, cal_arr: np.ndarray, c300: np.ndarray, lo: str, hi: str) -> dict[str, Any]:
    m = (cal_arr >= lo) & (cal_arr <= hi)
    c3 = c300[m]
    c3_nav = float(np.prod(1.0 + c3)) if len(c3) else 1.0
    st = tdf[(tdf["dt"] >= lo) & (tdf["dt"] <= hi)] if not tdf.empty else tdf

    out: dict[str, Any] = {"n": int(len(st)), "c300": round(c3_nav, 4)}
    for bps, dr, col in [(80, dr80, "net_ret_080"), (120, dr120, "net_ret_120")]:
        s = dr[m]
        nav = float(np.prod(1.0 + s)) if len(s) else 1.0
        cv = np.cumprod(1.0 + s) if len(s) else np.array([1.0])
        pk = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
        mdd = float(np.max((pk - cv) / np.maximum(pk, 1e-12)) * 100.0) if len(cv) else 0.0
        r = st[col].to_numpy(float) if not st.empty else np.array([], dtype=float)
        r = r[np.isfinite(r)]
        wr = float(np.mean(r > 0) * 100.0) if len(r) else 0.0
        dew = float(st.groupby("dt")[col].mean().mean() * 100.0) if not st.empty else 0.0
        sr = np.sort(r)
        st2_nav = nav
        for k in (-1, -2):
            if len(sr) >= abs(k) and sr[k] > 0:
                st2_nav /= (1.0 + sr[k])
        out[f"nav{bps}"] = nav
        out[f"mdd{bps}"] = mdd
        out[f"wr{bps}"] = wr
        out[f"dew{bps}"] = dew
        out[f"ex300_{bps}"] = (nav - c3_nav) * 100.0
        out[f"st2_nav{bps}"] = st2_nav
    return out


def _summarize_loo(base_ev: dict, var_ev: dict, cal_arr: np.ndarray, c300: np.ndarray, eq_ev: dict | None = None) -> dict[str, dict[str, Any]]:
    res = {}
    bt, vt = base_ev["tdf"], var_ev["tdf"]
    for wn, lo, hi in WINDOWS:
        bm = _perf_win(bt, base_ev["dr80"], base_ev["dr120"], cal_arr, c300, lo, hi)
        vm = _perf_win(vt, var_ev["dr80"], var_ev["dr120"], cal_arr, c300, lo, hi)
        bs = bt[(bt["dt"] >= lo) & (bt["dt"] <= hi)] if not bt.empty else bt
        vs = vt[(vt["dt"] >= lo) & (vt["dt"] <= hi)] if not vt.empty else vt
        bk = {(str(r.dt), str(r.c6)): (float(r.net_ret_080), float(r.net_ret_120)) for r in bs.itertuples(index=False)} if not bs.empty else {}
        vk = {(str(r.dt), str(r.c6)): (float(r.net_ret_080), float(r.net_ret_120)) for r in vs.itertuples(index=False)} if not vs.empty else {}
        drp = [bk[k] for k in bk if k not in vk]
        add = [vk[k] for k in vk if k not in bk]

        row: dict[str, Any] = {
            "base_n": bm["n"], "var_n": vm["n"], "drop_n": len(drp), "add_n": len(add), "diff_n": len(drp) + len(add),
            "drop_avg80": round(float(np.mean([x[0] for x in drp]) * 100.0), 2) if drp else np.nan,
            "add_avg80": round(float(np.mean([x[0] for x in add]) * 100.0), 2) if add else np.nan,
            "drop_avg120": round(float(np.mean([x[1] for x in drp]) * 100.0), 2) if drp else np.nan,
            "add_avg120": round(float(np.mean([x[1] for x in add]) * 100.0), 2) if add else np.nan,
        }
        for bps in (80, 120):
            idx = 0 if bps == 80 else 1
            dn = (vm[f"nav{bps}"] / max(bm[f"nav{bps}"], 1e-8) - 1.0) * 100.0
            row[f"base_nav{bps}"] = round(bm[f"nav{bps}"], 4)
            row[f"var_nav{bps}"] = round(vm[f"nav{bps}"], 4)
            row[f"d_nav{bps}_pct"] = round(dn, 2)
            row[f"d_mdd{bps}_pp"] = round(vm[f"mdd{bps}"] - bm[f"mdd{bps}"], 2)
            row[f"d_wr{bps}_pp"] = round(vm[f"wr{bps}"] - bm[f"wr{bps}"], 2)
            row[f"d_dew{bps}_pp"] = round(vm[f"dew{bps}"] - bm[f"dew{bps}"], 2)
            row[f"d_ex300_{bps}_pp"] = round(vm[f"ex300_{bps}"] - bm[f"ex300_{bps}"], 2)
            row[f"st2_d_nav{bps}_pct"] = round((vm[f"st2_nav{bps}"] / max(bm[f"st2_nav{bps}"], 1e-8) - 1.0) * 100.0, 2)
            # Diff-specific Top-2 Win Trim
            if dn > 0 and add:
                top2_a = sorted([x[idx] for x in add if x[idx] > 0], reverse=True)[:2]
                v_ex = vm[f"nav{bps}"] / np.prod([1.0 + x for x in top2_a]) if top2_a else vm[f"nav{bps}"]
                row[f"diff_st2_d_nav{bps}_pct"] = round((v_ex / max(bm[f"nav{bps}"], 1e-8) - 1.0) * 100.0, 2)
            elif dn < 0 and drp:
                top2_d = sorted([x[idx] for x in drp if x[idx] > 0], reverse=True)[:2]
                b_ex = bm[f"nav{bps}"] / np.prod([1.0 + x for x in top2_d]) if top2_d else bm[f"nav{bps}"]
                row[f"diff_st2_d_nav{bps}_pct"] = round((vm[f"nav{bps}"] / max(b_ex, 1e-8) - 1.0) * 100.0, 2)
            else:
                row[f"diff_st2_d_nav{bps}_pct"] = round(dn, 2)
        # Paired daily return Welch/paired p-value on active diff days
        d_diff = var_ev["dr120"][(cal_arr >= lo) & (cal_arr <= hi)] - base_ev["dr120"][(cal_arr >= lo) & (cal_arr <= hi)]
        nz = d_diff[np.abs(d_diff) > 1e-9]
        if len(nz) >= 3 and np.std(nz, ddof=1) > 1e-12:
            _, pv = sp_stats.ttest_1samp(nz, 0.0)
            row["diff_p_val"] = round(float(pv), 4)
        else:
            row["diff_p_val"] = 1.0
        if eq_ev is not None:
            em = _perf_win(eq_ev["tdf"], eq_ev["dr80"], eq_ev["dr120"], cal_arr, c300, lo, hi)
            row["eqN_n"] = em["n"]
            row["eqN_d_nav120_pct"] = round((em["nav120"] / max(bm["nav120"], 1e-8) - 1.0) * 100.0, 2)
            row["eqN_d_nav80_pct"] = round((em["nav80"] / max(bm["nav80"], 1e-8) - 1.0) * 100.0, 2)
        else:
            row["eqN_n"] = vm["n"]
            row["eqN_d_nav120_pct"] = row["d_nav120_pct"]
            row["eqN_d_nav80_pct"] = row["d_nav80_pct"]
        res[wn] = row
    return res


def _calib_eqn(n_base: int, n_var: int, eval_thr_fn: Callable[[float], dict]) -> dict | None:
    if n_var == n_base:
        return None
    a, b = (-35.0, 0.0) if n_var < n_base else (0.0, 35.0)
    best_ev, best_gap, best_off = None, abs(n_var - n_base), 0.0
    for _ in range(11):
        mid = 0.5 * (a + b)
        ev = eval_thr_fn(mid)
        nm = len(ev["tdf"])
        gap = abs(nm - n_base)
        if gap < best_gap or (gap == best_gap and abs(mid) < abs(best_off)):
            best_ev, best_gap, best_off = ev, gap, mid
        if nm == n_base:
            break
        if nm > n_base:
            a = mid
        else:
            b = mid
    return best_ev


def run_all_standalone() -> None:
    t0 = time.time()
    meta = pickle.load(open(DECAY_CACHE / "meta_cal.pkl", "rb"))
    cal, c300 = meta["cal_5y"], meta["c300"]
    cal_arr = np.array(cal, dtype="<U10")
    all_rows = []
    all_diffs = {}

    # 1. s_1to2 (raw_1to2.pkl — 34 active + 2 S4.4 removed)
    r12 = pd.read_pickle(RAW_1TO2_PKL)
    atoms_12 = [c for c in r12.columns if c.startswith("f_")]
    def _eval_12(sc_v: np.ndarray, sp_v: np.ndarray, thr_off: float = 0.0) -> dict:
        m = (sc_v >= r12["thr_vec"].to_numpy(float) + thr_off) & (sp_v >= 45.0)
        sub = r12.loc[m, ["dt", "exit_dt", "buy_hhmm", "exit_hhmm", "c6", "name", "net_ret_030", "net_ret_080", "mtm_pairs_030", "exit_at_open", "sv_off"]].copy()
        sub["_sc_use"] = sc_v[m]
        return _slot_and_mtm_dual(sub.to_dict("records"), "1to2", cal)

    sc12_0 = r12["s45_score"].to_numpy(float)
    sp12_0 = r12["sp_score"].to_numpy(float)
    ev12_b = _eval_12(sc12_0, sp12_0)
    for col in atoms_12:
        v = r12[col].to_numpy(float)
        sc = sc12_0 - v
        sp = sp12_0 - (v if col.startswith("f_sp_") else (0.5 * v if col == "f_yizi_gran" else 0.0))
        ev_v = _eval_12(sc, sp)
        ev_eq = _calib_eqn(len(ev12_b["tdf"]), len(ev_v["tdf"]), lambda o: _eval_12(sc, sp, o))
        sm = _summarize_loo(ev12_b, ev_v, cal_arr, c300, ev_eq)
        for wn, r in sm.items():
            all_rows.append({"strategy": "s_1to2", "factor": col, "window": wn, **r})
        all_diffs[("s_1to2", col)] = (ev12_b["tdf"], ev_v["tdf"])
    print(f"[s_1to2] {len(atoms_12)} factors done (base_n={len(ev12_b['tdf'])})", flush=True)

    # 2. s_2to3 (pool_2to3.pkl — 19 factors)
    p23 = pickle.load(open(DECAY_CACHE / "pool_2to3.pkl", "rb"))
    dh, dt = p23["df_h"], p23["df_tf"]
    atoms_23 = list(p23["atom_cols"])
    def _eval_23(sch: np.ndarray, sct: np.ndarray, thr_off: float = 0.0) -> dict:
        parts = []
        for is_tf, df, sc_v in [(False, dh, sch), (True, dt, sct)]:
            m = df["open_pct"].between(-0.065, 0.025).to_numpy(bool) & (df["plate_sz"].to_numpy(int) < 15) & (sc_v >= 90.0 + thr_off) & df["net_ret_080"].notna().to_numpy(bool) & (~df["w1_veto_a18"].to_numpy(bool))
            if is_tf:
                m &= df["core_gate"].fillna(False).to_numpy(bool)
            m &= ~((df["dt"].astype(str).to_numpy() >= "2025-01-01") & (df["sv_org_60d"].fillna(0).to_numpy(int) >= 20))
            if m.any():
                sub = df.loc[m, ["dt", "exit_dt", "buy_hhmm", "exit_hhmm", "c6", "name", "open_pct", "plate_sz", "net_ret_030", "net_ret_080", "mtm_pairs_030"]].copy()
                sub["_sc_use"] = sc_v[m]
                sub["exit_at_open"] = False
                parts.append(sub)
        df_all = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        return _slot_and_mtm_dual(df_all.to_dict("records") if not df_all.empty else [], "2to3", cal)

    sch0, sct0 = dh["base_sc"].to_numpy(float), dt["base_sc"].to_numpy(float)
    ev23_b = _eval_23(sch0, sct0)
    for col in atoms_23:
        sch, sct = sch0 - dh[col].to_numpy(float), sct0 - dt[col].to_numpy(float)
        ev_v = _eval_23(sch, sct)
        ev_eq = _calib_eqn(len(ev23_b["tdf"]), len(ev_v["tdf"]), lambda o: _eval_23(sch, sct, o))
        sm = _summarize_loo(ev23_b, ev_v, cal_arr, c300, ev_eq)
        for wn, r in sm.items():
            all_rows.append({"strategy": "s_2to3", "factor": col, "window": wn, **r})
        all_diffs[("s_2to3", col)] = (ev23_b["tdf"], ev_v["tdf"])
    print(f"[s_2to3] {len(atoms_23)} factors done (base_n={len(ev23_b['tdf'])})", flush=True)

    # 3. s_3to4 (pool_3to4.pkl — 21 factors)
    p34 = pickle.load(open(DECAY_CACHE / "pool_3to4.pkl", "rb"))
    df34 = p34["df_all"]
    atoms_34 = list(p34["atom_cols"])
    def _eval_34(sc_v: np.ndarray, thr_off: float = 0.0) -> dict:
        m = df34["can_buy"].to_numpy(bool) & df34["bmask"].to_numpy(bool) & (~df34["w1_veto_a18"].to_numpy(bool)) & (sc_v >= 90.0 + thr_off)
        sub = df34.loc[m, ["dt", "exit_dt", "buy_hhmm", "exit_hhmm", "c6", "name", "prio_tie", "net_ret_030", "net_ret_080", "mtm_pairs_030", "exit_at_open"]].copy()
        sub["_sc_use"] = sc_v[m]
        return _slot_and_mtm_dual(sub.to_dict("records") if not sub.empty else [], "3to4", cal)

    sc34_0 = df34["sc_s45"].to_numpy(float)
    ev34_b = _eval_34(sc34_0)
    for col in atoms_34:
        sc = sc34_0 - df34[col].to_numpy(float)
        ev_v = _eval_34(sc)
        ev_eq = _calib_eqn(len(ev34_b["tdf"]), len(ev_v["tdf"]), lambda o: _eval_34(sc, o))
        sm = _summarize_loo(ev34_b, ev_v, cal_arr, c300, ev_eq)
        for wn, r in sm.items():
            all_rows.append({"strategy": "s_3to4", "factor": col, "window": wn, **r})
        all_diffs[("s_3to4", col)] = (ev34_b["tdf"], ev_v["tdf"])
    print(f"[s_3to4] {len(atoms_34)} factors done (base_n={len(ev34_b['tdf'])})", flush=True)

    # 4. s_4to5 (pool_4to5.pkl — 17 factors)
    p45 = pickle.load(open(DECAY_CACHE / "pool_4to5.pkl", "rb"))
    df45 = p45["df_all"]
    atoms_45 = list(p45["atom_cols"])
    def _eval_45(sc_v: np.ndarray, thr_off: float = 0.0) -> dict:
        m = df45["can_buy"].to_numpy(bool) & df45["in_base_pool"].fillna(False).to_numpy(bool) & (~df45["w1_veto_a18"].to_numpy(bool)) & (sc_v >= 114.0 + thr_off)
        sub = df45.loc[m, ["dt", "exit_dt", "buy_hhmm", "exit_hhmm", "c6", "name", "net_ret_030", "net_ret_080", "mtm_pairs_030", "exit_at_open"]].copy()
        sub["_sc_use"] = sc_v[m]
        return _slot_and_mtm_dual(sub.to_dict("records") if not sub.empty else [], "4to5", cal)

    sc45_0 = df45["sc_s45"].to_numpy(float)
    ev45_b = _eval_45(sc45_0)
    for col in atoms_45:
        sc = sc45_0 - df45[col].to_numpy(float)
        ev_v = _eval_45(sc)
        ev_eq = _calib_eqn(len(ev45_b["tdf"]), len(ev_v["tdf"]), lambda o: _eval_45(sc, o))
        sm = _summarize_loo(ev45_b, ev_v, cal_arr, c300, ev_eq)
        for wn, r in sm.items():
            all_rows.append({"strategy": "s_4to5", "factor": col, "window": wn, **r})
        all_diffs[("s_4to5", col)] = (ev45_b["tdf"], ev_v["tdf"])
    print(f"[s_4to5] {len(atoms_45)} factors done (base_n={len(ev45_b['tdf'])})", flush=True)

    # 5. s_high S6.0 baseline (drop f_qu1, f_kpl_theme, f_top_locked — 19 active + sweet_bonus = 20)
    psh = pickle.load(open(DECAY_CACHE / "pool_shigh.pkl", "rb"))
    hv = psh["df_all"]
    removed_s60 = {"f_qu1", "f_kpl_theme", "f_top_locked"}
    atoms_sh = [c for c in psh["atom_cols"] if c not in removed_s60]
    sc_sh_s60 = hv["base_v51"].to_numpy(float) - hv["f_qu1"].to_numpy(float) - hv["f_kpl_theme"].to_numpy(float) - hv["f_top_locked"].to_numpy(float)
    def _eval_sh(sc_pre: np.ndarray, use_sweet: bool = True, thr_off: float = 0.0) -> dict:
        ev = ee.eval_shigh(psh, cal, c300, sc_pre, flags={"no_sweet": not use_sweet}, thr=88.0 + thr_off)
        pk = ev["_picked"]
        if pk.empty:
            return _slot_and_mtm_dual([], "shigh", cal)
        rows = pk.to_dict("records")
        for r in rows:
            r.setdefault("exit_dt", r["dt"])
            r.setdefault("buy_hhmm", 925)
            r.setdefault("exit_hhmm", 1500)
            r.setdefault("exit_at_open", False)
        # Recompute dr80, dr120 cleanly from ev["_dr80"]? Better: exact _compute_mtm_80_120 from _picked!
        # Wait: ee.eval_shigh filtered to non-untrig in _picked, so we need mtm_pairs_030 on pk:
        # Look up mtm_030 from hv
        lu = {(str(r.buy_date)[:10], str(r.code6).zfill(6)): (r.mtm_030, float(r.net_ret_030), float(r.net_ret_080)) for r in hv.itertuples(index=False)}
        recs = []
        for r in rows:
            k = (str(r["dt"])[:10], str(r["c6"]).zfill(6))
            m030, r30, r80 = lu[k]
            recs.append({"dt": k[0], "c6": k[1], "name": r["name"], "net_ret_030": r30, "net_ret_080": r80, "mtm_pairs_030": m030, "_sc_use": r["_sc_use"]})
        dr80, dr120, tdf = _compute_mtm_80_120(recs, cal)
        return {"dr80": dr80, "dr120": dr120, "tdf": tdf}

    evsh_b = _eval_sh(sc_sh_s60, use_sweet=True)
    for col in atoms_sh + ["sweet_bonus"]:
        if col == "sweet_bonus":
            ev_v = _eval_sh(sc_sh_s60, use_sweet=False)
            ev_eq = None
        else:
            sc = sc_sh_s60 - hv[col].to_numpy(float)
            ev_v = _eval_sh(sc, use_sweet=True)
            ev_eq = _calib_eqn(len(evsh_b["tdf"]), len(ev_v["tdf"]), lambda o: _eval_sh(sc, use_sweet=True, thr_off=o))
        sm = _summarize_loo(evsh_b, ev_v, cal_arr, c300, ev_eq)
        for wn, r in sm.items():
            all_rows.append({"strategy": "s_high", "factor": col, "window": wn, **r})
        all_diffs[("s_high", col)] = (evsh_b["tdf"], ev_v["tdf"])
    print(f"[s_high] {len(atoms_sh)+1} factors done (base_n={len(evsh_b['tdf'])})", flush=True)

    # 6. s_fangong M4+5F (16 factors)
    pfg = pickle.load(open(CACHE / "pool_fangong.pkl", "rb"))
    mkt_fg, sub_fg, atoms_fg = pfg["mkt"], pfg["sub"].copy(), pfg["atom_cols"]
    def _eval_fg(sc_col_arr: np.ndarray) -> dict:
        s_tmp = sub_fg.copy()
        s_tmp["_sc_tmp"] = sc_col_arr
        r30, r80, _ = p2fg.build_fangong_baskets(mkt_fg, s_tmp, score_col="_sc_tmp", cal_hi="2026-12-03")
        recs = []
        for r3, r8 in zip(r30.to_dict("records"), r80.to_dict("records")):
            recs.append({
                "dt": r8["buy_date"], "c6": r8["code6"], "name": r8["name"],
                "net_ret_030": float(r3["net_ret"]), "net_ret_080": float(r8["net_ret"]),
                "mtm_pairs_030": r3["mtm_pairs_json"], "_sc_use": float(r8["score"]),
            })
        dr80, dr120, tdf = _compute_mtm_80_120(recs, cal)
        return {"dr80": dr80, "dr120": dr120, "tdf": tdf}

    scfg_0 = sub_fg["m4_5f_rebuilt"].to_numpy(float)
    evfg_b = _eval_fg(scfg_0)
    for col in atoms_fg:
        sc = scfg_0 - sub_fg[col].to_numpy(float)
        ev_v = _eval_fg(sc)
        sm = _summarize_loo(evfg_b, ev_v, cal_arr, c300, None)
        for wn, r in sm.items():
            all_rows.append({"strategy": "s_fangong", "factor": col, "window": wn, **r})
        all_diffs[("s_fangong", col)] = (evfg_b["tdf"], ev_v["tdf"])
    print(f"[s_fangong] {len(atoms_fg)} factors done (base_n={len(evfg_b['tdf'])})", flush=True)

    df_out = pd.DataFrame(all_rows)
    # Apply BH-FDR across all active 5Y tests (excluding already-removed S4.4 f_sp_nbad, f_bon_tp_ir)
    m5 = df_out["window"] == "5Y"
    pvals = df_out.loc[m5, "diff_p_val"].to_numpy(float)
    n_tot = len(pvals)
    order = np.argsort(pvals)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, n_tot + 1)
    qvals = np.minimum.accumulate((pvals[order] * n_tot / np.arange(1, n_tot + 1))[::-1])[::-1]
    q_mapped = np.empty_like(qvals)
    q_mapped[order] = np.minimum(qvals, 1.0)
    fdr_map = dict(zip(zip(df_out.loc[m5, "strategy"], df_out.loc[m5, "factor"]), q_mapped))
    df_out["bh_fdr_5y"] = [round(fdr_map[(s, f)], 4) for s, f in zip(df_out["strategy"], df_out["factor"])]

    df_out.to_csv(CUR / "w7_standalone_loo_all6.csv", index=False)
    pickle.dump(all_diffs, open(CACHE / "standalone_diffs.pkl", "wb"))
    print(f"[step2 DONE in {time.time()-t0:.1f}s] rows={len(df_out)}, n_tests_5y={n_tot}", flush=True)


if __name__ == "__main__":
    run_all_standalone()
