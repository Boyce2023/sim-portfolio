#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_midday_helpers.py
Shared helper utilities for V3.2 midday extension empirical audit:
- Zero-survivorship-bias context ticker extension for 11:30 false positives
- 11:30 signal dict builder + precision/recall/false-positive forward path stats
- Midday M3 exit trigger predicates + warning-tag forward outcome analysis
- 30m K-line entry/exit ratio reconciliation
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v32_midday_extension_audit_20261202")
SIM = Path("/Users/huaichuaibeimeng/claude-projects") / "sim-portfolio"
BD_FULL = Path("/tmp/v3_refine_bundle_full")
BD_TRUNC = Path("/tmp/v3_refine_bundle_trunc")

for _p in (
    str(OUT_DIR),
    str(SIM / "backtests_astock2/v32_overnight_grand_audit_20261202"),
    str(SIM / "backtests_astock2/v3_s4_s5_rescue_audit_20261201"),
    str(SIM / "backtests_astock2/v3_s4_deep_refine_and_s5_contrarian_20261202"),
    str(SIM / "backtests_astock/astock_beta_v2/v3_part6_grand_merge_shootout"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _core_sim as cs  # noqa: E402
import _p6_common as p6  # noqa: E402
import _v32_sim_engine as vs  # noqa: E402
import run_s4_s5_rescue as r0  # noqa: E402

STRAT_SETS: list[tuple[str, dict[str, tuple[str, int, int]]]] = [
    ("S1_ALONE", {"S1": vs.V32_SPEC["S1"]}),
    ("S2_ALONE", {"S2": vs.V32_SPEC["S2"]}),
    ("S3_ALONE", {"S3": vs.V32_SPEC["S3"]}),
    ("S4_ALONE", {"S4": vs.V32_SPEC["S4"]}),
    ("V32_MERGE", vs.V32_SPEC),
]

FAM_TO_SIGKEY = {k: v[0] for k, v in vs.V32_SPEC.items()}


def extend_ctx_for_midday_signals(ctx: dict, sig1130_df: pd.DataFrame, nf_dir: Path) -> int:
    """Extend bundle SimEnv with any 11:30 false-positive tickers absent from sim_bundle.npz."""
    env = ctx["env"]
    have_codes = set(str(c) for c in env.codes)
    need_codes = set(sig1130_df["code"].astype(str)) - have_codes
    if not need_codes:
        return 0
    dates_all = np.load(nf_dir / "dates.npy").astype("<U10")
    i0 = int(np.searchsorted(dates_all, str(env.dates[0]), side="left"))
    sl = slice(i0, i0 + env.T)
    tickers_all = np.load(nf_dir / "tickers.npy").astype(str)
    codes_all = np.load(nf_dir / "codes.npy").astype(str)
    bt_all = np.load(nf_dir / "board_type.npy").astype(np.int8)
    t2j_all = {str(tk): j for j, tk in enumerate(tickers_all)}
    c2tk_all = {str(c): str(tk) for c, tk in zip(codes_all, tickers_all)}
    tk2m = {str(tk): m for m, tk in enumerate(env.tickers)}
    extra_tks = sorted({c2tk_all[c] for c in need_codes if c in c2tk_all})
    cs._extend_env_tickers(env, nf_dir, sl, env.dates, tickers_all, codes_all, bt_all, t2j_all, tk2m, extra_tks)
    ctx["tk2m"] = tk2m
    return len(extra_tks)


def build_sigs_override_from_1130(
    ctx: dict,
    sig1130_df: pd.DataFrame,
    am_frac: float = 0.55,
    macro_df: pd.DataFrame | None = None,
    macro_mode: str = "1130_EST",
) -> tuple[dict, dict]:
    """Convert signals_1130 rows for am_frac into simulator sigs_override & v3_tags_override."""
    env = ctx["env"]
    c2m = {str(c): m for m, c in enumerate(env.codes)}
    d2t = {str(d): t for t, d in enumerate(env.dates)}
    sub = sig1130_df[np.isclose(sig1130_df["am_frac"].to_numpy(float), float(am_frac))].copy()

    # Optional macro_mode sensitivity ('1130_EST' is already applied; 'PRIOR_FROZEN' additionally masks)
    gate_ok_map: dict[tuple[str, int], bool] = {}
    if macro_df is not None and macro_mode != "1130_EST":
        col_b = "g1b_prev" if macro_mode == "PRIOR_FROZEN" else "g1b_eod"
        col_c = "g1c_prev" if macro_mode == "PRIOR_FROZEN" else "g1c_eod"
        col_r = "reb_prev" if macro_mode == "PRIOR_FROZEN" else "reb_eod"
        for row in macro_df.itertuples(index=False):
            ti = d2t.get(str(row.date), -1)
            if ti < 0:
                continue
            gb = bool(getattr(row, col_b))
            gc_v = bool(getattr(row, col_c))
            rb = bool(getattr(row, col_r))
            gate_ok_map[("S1", ti)] = True
            gate_ok_map[("S2", ti)] = bool(gc_v and rb)
            gate_ok_map[("S3", ti)] = gb
            gate_ok_map[("S4", ti)] = (not gc_v)

    sigs_ovr: dict[str, dict[int, list[dict]]] = {sk: {} for sk in FAM_TO_SIGKEY.values()}
    tags_ovr: dict[tuple[int, int], dict] = {}
    sub = sub.sort_values(["fam", "t", "rank", "code"])
    for r in sub.itertuples(index=False):
        fam = str(r.fam)
        t_i = d2t.get(str(r.date), int(r.t))
        m_i = c2m.get(str(r.code), -1)
        if m_i < 0 or t_i < 0 or t_i >= env.T:
            continue
        if gate_ok_map and not gate_ok_map.get((fam, t_i), True):
            continue
        sk = FAM_TO_SIGKEY[fam]
        gap_v = float(r.gap_1300_pct) if pd.notna(r.gap_1300_pct) else 0.0
        r20_v = float(r.r20) if pd.notna(r.r20) else 0.0
        sigs_ovr[sk].setdefault(t_i, []).append({
            "m": m_i,
            "score": int(r.score),
            "rank": int(r.rank),
            "r20": r20_v,
            "name": str(r.code),
            "sw2": "NA",
            "buyable_next": bool(r.buyable_1300),
            "gap_pct": gap_v,
        })
        tags_ovr[(t_i, m_i)] = {"s5a_strict": bool(r.s5a_strict)}
    return sigs_ovr, tags_ovr


def load_eod_signal_sets(ctx: dict) -> dict[str, set[tuple[str, str]]]:
    """Load exact EOD truth signal sets (post-s5a_strict for V3) from ctx['sigs']."""
    env = ctx["env"]
    out: dict[str, set[tuple[str, str]]] = {}
    for fam, (sk, thr, _) in vs.V32_SPEC.items():
        s_set: set[tuple[str, str]] = set()
        use_s5a = fam in ("S1", "S2", "S3")
        for ts, lst in ctx["sigs"][sk].items():
            ds = str(env.dates[ts])
            for c in lst:
                if int(c["score"]) < thr:
                    continue
                if use_s5a and ctx["v3_tags"].get((ts, c["m"]), {}).get("s5a_strict", False):
                    continue
                s_set.add((ds, str(env.codes[c["m"]])))
        out[fam] = s_set
    return out


def eval_radar_precision_recall(
    ctx: dict,
    sig1130_df: pd.DataFrame,
    mac_df: pd.DataFrame,
    intraday: dict[tuple[int, int], dict],
    eod_sets: dict[str, set[tuple[str, str]]],
    am_frac: float = 0.55,
) -> tuple[list[dict], list[dict]]:
    """Compute exact 11:30 radar precision, recall, FP breakdown, and FP forward outcomes."""
    env = ctx["env"]
    d2t = {str(d): t for t, d in enumerate(env.dates)}
    c2m = {str(c): m for m, c in enumerate(env.codes)}
    sub = sig1130_df[np.isclose(sig1130_df["am_frac"].to_numpy(float), float(am_frac))].copy()
    sub = sub[~sub["s5a_strict"] | (sub["fam"] == "S4")].copy()

    mac_by_d = mac_df.set_index("date").to_dict("index")
    radar_rows = []
    fp_outcome_rows = []

    for fam in ("S1", "S2", "S3", "S4"):
        s_sub = sub[sub["fam"] == fam]
        pred_set = set(zip(s_sub["date"].astype(str), s_sub["code"].astype(str)))
        eod_set = eod_sets[fam]
        tp_set = pred_set & eod_set
        fp_set = pred_set - eod_set
        fn_set = eod_set - pred_set

        prec = len(tp_set) / len(pred_set) * 100.0 if pred_set else 0.0
        rec = len(tp_set) / len(eod_set) * 100.0 if eod_set else 0.0
        fp_pct = len(fp_set) / len(pred_set) * 100.0 if pred_set else 0.0

        # FP attribution & forward return paths from D0 13:00
        fp_macro_flip = 0
        fp_buyable_cnt = 0
        fp_sealed_zt_cnt = 0
        pm_rets, d1_rets, d3_rets, d5_rets, d10_rets = [], [], [], [], []
        for ds, c6 in sorted(fp_set):
            mr = mac_by_d.get(ds, {})
            if fam == "S2" and not (mr.get("g1c_eod", True) and mr.get("reb_eod", True)):
                fp_macro_flip += 1
            elif fam == "S3" and not mr.get("g1b_eod", True):
                fp_macro_flip += 1
            elif fam == "S4" and mr.get("g1c_eod", False):
                fp_macro_flip += 1

            t_i = d2t.get(ds, -1)
            m_i = c2m.get(c6, -1)
            bar = intraday.get((t_i, m_i)) if (t_i >= 0 and m_i >= 0) else None
            if bar is None:
                continue
            if bar.get("sealed_zt_1300", False):
                fp_sealed_zt_cnt += 1
            if not bar.get("buyable_1300", False) or not np.isfinite(bar.get("adj_o_1300", np.nan)):
                continue
            fp_buyable_cnt += 1
            px0 = float(bar["adj_o_1300"])
            c1500 = float(bar["adj_c_1500"]) if np.isfinite(bar.get("adj_c_1500", np.nan)) else float(env.ac_ff[t_i, m_i])
            if np.isfinite(c1500) and c1500 > 0:
                pm_rets.append((c1500 / px0 - 1.0) * 100.0)
            for k_d, lst in [(1, d1_rets), (3, d3_rets), (5, d5_rets), (10, d10_rets)]:
                tk = t_i + k_d
                if tk < env.T and np.isfinite(env.ac_ff[tk, m_i]) and env.ac_ff[tk, m_i] > 0:
                    lst.append((float(env.ac_ff[tk, m_i]) / px0 - 1.0 - 0.003) * 100.0)

        # FN (missed at 11:30, surged in PM) forward D1 09:25 -> D+H return
        H_fam = vs.V32_SPEC[fam][2]
        fn_rets = []
        fn_buyable = 0
        for ds, c6 in sorted(fn_set):
            t_i = d2t.get(ds, -1)
            m_i = c2m.get(c6, -1)
            if t_i >= 0 and m_i >= 0 and (t_i + 1) < env.T and env.buy_d[t_i + 1, m_i] and np.isfinite(env.ao[t_i + 1, m_i]) and env.ao[t_i + 1, m_i] > 0:
                fn_buyable += 1
                tx = min(env.T - 1, t_i + 1 + H_fam)
                if np.isfinite(env.ao[tx, m_i]) and env.ao[tx, m_i] > 0:
                    fn_rets.append((float(env.ao[tx, m_i]) / float(env.ao[t_i + 1, m_i]) - 1.0 - 0.003) * 100.0)

        def _s(lst: list[float]) -> tuple[float | None, float | None, float | None, float | None]:
            if not lst:
                return None, None, None, None
            a = np.array(lst, dtype=float)
            return round(float(a.mean()), 2), round(float(np.median(a)), 2), round(float((a > 0).mean() * 100.0), 1), round(float(np.percentile(a, 10)), 2)

        pm_m, pm_md, pm_w, pm_p10 = _s(pm_rets)
        d1_m, d1_md, d1_w, _ = _s(d1_rets)
        d3_m, d3_md, d3_w, _ = _s(d3_rets)
        d5_m, d5_md, d5_w, d5_p10 = _s(d5_rets)
        d10_m, d10_md, d10_w, d10_p10 = _s(d10_rets)
        fn_m, fn_md, fn_w, _ = _s(fn_rets)

        radar_rows.append({
            "am_frac": am_frac, "fam": fam,
            "n_1130": len(pred_set), "n_eod": len(eod_set),
            "tp": len(tp_set), "fp": len(fp_set), "fn": len(fn_set),
            "precision_pct": round(prec, 1), "recall_pct": round(rec, 1), "fp_pct": round(fp_pct, 1),
            "fp_macro_flip": fp_macro_flip, "fp_sealed_zt_1300": fp_sealed_zt_cnt, "fp_buyable_1300": fp_buyable_cnt,
            "fp_pm_mean": pm_m, "fp_pm_wr": pm_w,
            "fp_d1_mean": d1_m, "fp_d3_mean": d3_m,
            "fp_d5_mean": d5_m, "fp_d5_med": d5_md, "fp_d5_wr": d5_w, "fp_d5_p10": d5_p10,
            "fp_d10_mean": d10_m, "fp_d10_med": d10_md, "fp_d10_wr": d10_w, "fp_d10_p10": d10_p10,
            "fn_buyable": fn_buyable, "fn_H_mean": fn_m, "fn_H_med": fn_md, "fn_H_wr": fn_w,
        })
        fp_outcome_rows.append({
            "am_frac": am_frac, "fam": fam,
            "fp_count": len(fp_set), "fp_buyable": fp_buyable_cnt,
            "pm_mean": pm_m, "pm_med": pm_md, "pm_wr": pm_w, "pm_p10": pm_p10,
            "d1_mean": d1_m, "d1_wr": d1_w, "d3_mean": d3_m, "d3_wr": d3_w,
            "d5_mean": d5_m, "d5_med": d5_md, "d5_wr": d5_w, "d5_p10": d5_p10,
            "d10_mean": d10_m, "d10_med": d10_md, "d10_wr": d10_w, "d10_p10": d10_p10,
        })
    return radar_rows, fp_outcome_rows


def make_peak_fade_fn(env, amt20_yi: np.ndarray, surge_thr: float = 0.06, fade_thr: float = 0.03, vol_mult: float = 1.5, am_frac: float = 0.55):
    """Create Module 3 intraday peak-fade trigger fn(t, pos, bar) -> str | None."""
    def _fn(t: int, pos: dict, bar: dict | None) -> str | None:
        if bar is None:
            return None
        m = pos["m"]
        pac = float(env.pac[t, m])
        ref = pac if (np.isfinite(pac) and pac > 0) else float(env.ac_ff[t - 1, m])
        ah_am = float(bar.get("adj_h_am", np.nan))
        c1130 = float(bar.get("adj_c_1130", np.nan))
        if not (np.isfinite(ref) and ref > 0 and np.isfinite(ah_am) and ah_am > 0 and np.isfinite(c1130) and c1130 > 0):
            return None
        if (ah_am / ref - 1.0) < surge_thr:
            return None
        if (c1130 / ah_am - 1.0) > -fade_thr:
            return None
        if vol_mult > 0.0:
            a20_y = float(amt20_yi[t - 1, m]) if t >= 1 else np.nan
            if not (np.isfinite(a20_y) and a20_y > 0):
                return None
            est_day_yi = (float(bar.get("amt_am", 0.0)) / am_frac) / 1e8
            if est_day_yi < vol_mult * a20_y:
                return None
        return f"NOON_PEAK_FADE_{int(surge_thr*100)}_{int(fade_thr*100)}"
    return _fn


def make_breakdown_fn(env, amt20_yi: np.ndarray, c3_ret_1130: np.ndarray, drop_thr: float = -0.04, vol_mult: float = 1.2, req_below_prev_low: bool = True, idx_drop_thr: float | None = None, am_frac: float = 0.55):
    """Create Module 3 intraday breakdown trigger fn(t, pos, bar) -> str | None."""
    def _fn(t: int, pos: dict, bar: dict | None) -> str | None:
        if idx_drop_thr is not None:
            if np.isfinite(c3_ret_1130[t]) and float(c3_ret_1130[t]) <= idx_drop_thr:
                return f"NOON_IDX_BRK_{int(abs(idx_drop_thr)*1000)}"
            if drop_thr >= 0.0:
                return None
        if bar is None:
            return None
        m = pos["m"]
        pac = float(env.pac[t, m])
        ref = pac if (np.isfinite(pac) and pac > 0) else float(env.ac_ff[t - 1, m])
        c1130 = float(bar.get("adj_c_1130", np.nan))
        if not (np.isfinite(ref) and ref > 0 and np.isfinite(c1130) and c1130 > 0):
            return None
        if (c1130 / ref - 1.0) > drop_thr:
            return None
        if req_below_prev_low:
            pal = float(env.al[t - 1, m]) if t >= 1 else np.nan
            if not (np.isfinite(pal) and pal > 0 and c1130 < pal):
                return None
        if vol_mult > 0.0:
            a20_y = float(amt20_yi[t - 1, m]) if t >= 1 else np.nan
            if not (np.isfinite(a20_y) and a20_y > 0):
                return None
            est_day_yi = (float(bar.get("amt_am", 0.0)) / am_frac) / 1e8
            if est_day_yi < vol_mult * a20_y:
                return None
        return f"NOON_BRK_{int(abs(drop_thr)*100)}"
    return _fn


def eval_warning_only_outcomes(env, trades_df: pd.DataFrame, intraday: dict[tuple[int, int], dict], pred_fn, mode_lbl: str, tag_name: str) -> dict:
    """Measure post-warning forward returns without mechanical selling (Mode A warning-tag role)."""
    rows = []
    total_hold_days = 0
    covered_hold_days = 0
    for tr in trades_df.itertuples(index=False):
        et, xt, m = int(tr.ent_t), int(tr.ex_t), -1
        # Map ticker back via env.tickers
        # Fast vectorized map passed or attribute? Use dict if needed; set externally or search
        rows_tr = (tr, et, xt)
        rows.append(rows_tr)
    tk2m = {str(tk): i for i, tk in enumerate(env.tickers)}
    trig_rows = []
    for tr, et, xt in rows:
        m = tk2m.get(str(tr.ticker), -1)
        if m < 0:
            continue
        end_d = xt + 1 if str(tr.exit_reason) == "HOLDING_OPEN_EOD" else xt
        for t in range(et + 1, end_d):
            total_hold_days += 1
            bar = intraday.get((t, m))
            if bar is not None:
                covered_hold_days += 1
            pos_mock = {"m": m, "ent_t": et, "px_in": float(tr.entry_adj_px), "H": 10}
            rsn = pred_fn(t, pos_mock, bar)
            if rsn and bar is not None and np.isfinite(bar.get("adj_o_1300", np.nan)) and bar.get("sellable_1300", False):
                px13 = float(bar["adj_o_1300"])
                c15 = float(bar["adj_c_1500"]) if np.isfinite(bar.get("adj_c_1500", np.nan)) else float(env.ac_ff[t, m])
                pm_r = (c15 / px13 - 1.0) * 100.0 if (np.isfinite(c15) and c15 > 0) else np.nan
                d3_r = (float(env.ac_ff[min(env.T - 1, t + 3), m]) / px13 - 1.0) * 100.0 if t + 3 < env.T else np.nan
                d5_r = (float(env.ac_ff[min(env.T - 1, t + 5), m]) / px13 - 1.0) * 100.0 if t + 5 < env.T else np.nan
                d10_r = (float(env.ac_ff[min(env.T - 1, t + 10), m]) / px13 - 1.0) * 100.0 if t + 10 < env.T else np.nan
                # Also compare remaining path to actual trade exit price!
                rem_to_ex = (float(tr.exit_adj_px) / px13 - 1.0) * 100.0
                trig_rows.append({
                    "ticker": str(tr.ticker), "date": str(env.dates[t]), "strat": str(tr.orig_strat),
                    "pm_pct": pm_r, "d3_pct": d3_r, "d5_pct": d5_r, "d10_pct": d10_r, "rem_to_exit_pct": rem_to_ex,
                })
    tdf = pd.DataFrame(trig_rows)
    if tdf.empty:
        return {"mode": mode_lbl, "tag": tag_name, "hold_days": total_hold_days, "covered_days": covered_hold_days, "triggers": 0}
    def _m(col: str) -> float | None:
        s = tdf[col].dropna()
        return round(float(s.mean()), 2) if len(s) else None
    def _md(col: str) -> float | None:
        s = tdf[col].dropna()
        return round(float(s.median()), 2) if len(s) else None
    def _neg(col: str) -> float | None:
        s = tdf[col].dropna()
        return round(float((s < 0).mean() * 100.0), 1) if len(s) else None
    return {
        "mode": mode_lbl, "tag": tag_name,
        "hold_days": total_hold_days, "covered_days": covered_hold_days,
        "coverage_pct": round(covered_hold_days / max(total_hold_days, 1) * 100.0, 2),
        "triggers": int(len(tdf)), "unique_trades": int(tdf["ticker"].nunique()),
        "pm_mean": _m("pm_pct"), "pm_med": _md("pm_pct"), "pm_neg_pct": _neg("pm_pct"),
        "d3_mean": _m("d3_pct"), "d5_mean": _m("d5_pct"), "d10_mean": _m("d10_pct"),
        "rem_to_exit_mean": _m("rem_to_exit_pct"), "rem_to_exit_med": _md("rem_to_exit_pct"),
        "rem_to_exit_pos_pct": round(float((tdf["rem_to_exit_pct"] > 0).mean() * 100.0), 1),
    }


def build_env_amt20_yi(env, nf_dir: Path) -> np.ndarray:
    """Extract (T, env.M) float32 amt20_yi aligned with env.tickers from NF dir."""
    dates_all = np.load(nf_dir / "dates.npy").astype("<U10")
    i0 = int(np.searchsorted(dates_all, str(env.dates[0]), side="left"))
    tks_all = np.load(nf_dir / "tickers.npy").astype(str)
    t2j = {str(tk): j for j, tk in enumerate(tks_all)}
    j_idx = np.array([t2j[str(tk)] for tk in env.tickers], dtype=np.int32)
    mm = np.load(nf_dir / "amt20_yi.npy", mmap_mode="r")[i0 : i0 + env.T]
    return np.asarray(mm[:, j_idx], dtype=np.float32)


def reconcile_midday_kline(trades_list: list[pd.DataFrame], intraday: dict[tuple[int, int], dict], ctx: dict) -> dict:
    """Reconcile simulated 13:00 and 09:25/EOD execution prices against daily & 30m bar ground truth."""
    import _audit_tools as at_ref
    all_tr = pd.concat([d for d in trades_list if not d.empty], ignore_index=True).drop_duplicates(subset=["ticker", "entry_date", "exit_date", "entry_timing", "exit_reason"])
    daily_only = all_tr[(all_tr["entry_timing"].isin(["0925", "D1_0925"])) & (~all_tr["exit_reason"].astype(str).str.contains("1300|NOON_"))].copy()
    daily_res = at_ref.verify_kline_ratios([daily_only]) if not daily_only.empty else {"ratio_checked_trades": 0, "ratio_passed": True}

    tk2m = {str(tk): i for i, tk in enumerate(ctx["env"].tickers)}
    d2t = {str(d): i for i, d in enumerate(ctx["env"].dates)}
    env = ctx["env"]
    max_1300_diff_pct = 0.0
    max_mixed_daily_diff_pct = 0.0
    checked_1300 = 0
    checked_mixed_daily = 0
    for r in all_tr.itertuples(index=False):
        m = tk2m.get(str(r.ticker), -1)
        if m < 0:
            continue
        t_e = d2t.get(str(r.entry_date), -1)
        t_x = d2t.get(str(r.exit_date), -1)
        if "1300" in str(r.entry_timing):
            bar = intraday.get((t_e, m))
            if bar and np.isfinite(bar.get("adj_o_1300", np.nan)):
                d_e = abs(float(r.entry_adj_px) - float(bar["adj_o_1300"])) / max(abs(float(bar["adj_o_1300"])), 1e-9) * 100.0
                max_1300_diff_pct = max(max_1300_diff_pct, d_e)
                checked_1300 += 1
        elif t_e >= 0 and np.isfinite(env.ao[t_e, m]):
            d_e = abs(float(r.entry_adj_px) - float(env.ao[t_e, m])) / max(abs(float(env.ao[t_e, m])), 1e-9) * 100.0
            max_mixed_daily_diff_pct = max(max_mixed_daily_diff_pct, d_e)
            checked_mixed_daily += 1
        if "1300" in str(r.exit_reason) or str(r.exit_reason).startswith("NOON_"):
            bar = intraday.get((t_x, m))
            if bar and np.isfinite(bar.get("adj_o_1300", np.nan)):
                d_x = abs(float(r.exit_adj_px) - float(bar["adj_o_1300"])) / max(abs(float(bar["adj_o_1300"])), 1e-9) * 100.0
                max_1300_diff_pct = max(max_1300_diff_pct, d_x)
                checked_1300 += 1
        elif t_x >= 0:
            ref_x = float(env.ac_ff[t_x, m]) if str(r.exit_reason) == "HOLDING_OPEN_EOD" else (float(env.ah[t_x, m]) if str(r.exit_reason).startswith("PEAK_IN_") else float(env.ao[t_x, m]))
            if np.isfinite(ref_x) and ref_x > 0:
                d_x = abs(float(r.exit_adj_px) - ref_x) / max(abs(ref_x), 1e-9) * 100.0
                max_mixed_daily_diff_pct = max(max_mixed_daily_diff_pct, d_x)
                checked_mixed_daily += 1
    return {
        "daily_reconcile": daily_res,
        "intraday_1300_checked_legs": checked_1300,
        "intraday_1300_max_diff_pct": round(max_1300_diff_pct, 8),
        "mixed_daily_checked_legs": checked_mixed_daily,
        "mixed_daily_max_diff_pct": round(max_mixed_daily_diff_pct, 8),
        "passed": bool(daily_res.get("ratio_passed", True) and max_1300_diff_pct < 1e-4 and max_mixed_daily_diff_pct < 1e-4),
    }
