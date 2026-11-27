#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_run_policy_bottom_experiments.py — Complete Empirical Audit of V22.0 Policy-Bottom Bull Windows
& Mainline Filtering / Position-Swapping Actions:
  1. Strategy-by-Strategy (all 7 incl. 4to5) & Mainline/Non-Mainline breakdown inside vs outside Tier A/B/C.
  2. Empty-Slot / Entry-Side Grid: 6 Windows x 23 Actions x 2 Architectures (ArchA Master581 & ArchB ReSimStrat).
  3. Holding-Position Early Exit / Slot-Freeing Grid (Uncond NextOpen, CondSwap, EntryPlusSwap, Same0925 vs StrictAfter0925).
  4. D15 Checks: FULL_5Y, IS_2124, OOS_2526, IS_2123, OOS_2426, WF_2326, Y2026, CSI300 & CSI1000 excess,
     ex_top3/5, 1000x paired permutation p-values, and 50bps slippage stress.
Zero yfinance (D12). Read-only on all upstream files.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from typing import Callable

import numpy as np
import pandas as pd

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import _pit_common as pc  # noqa: E402
import _p5_engine as p5  # noqa: E402
import _v22_engine as v22  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact V22.0 Baseline & Arch B Re-Simulation Helpers
# ---------------------------------------------------------------------------
def run_arch_a_sim(
    master_df: pd.DataFrame,
    keep_mask: np.ndarray,
    cal_5y: list[str],
    prio_penalty: np.ndarray | None = None,
    extra_df: pd.DataFrame | None = None,
    extra_rank: int = 950,
    fee_mode: str = "030",
) -> dict:
    """Single-slot simulation on Arch A (Master581 + optional extra suboptimal pool)."""
    df_use = master_df[keep_mask].copy()
    if prio_penalty is not None:
        pen_keep = np.asarray(prio_penalty, dtype=int)[keep_mask]
    else:
        pen_keep = np.zeros(len(df_use), dtype=int)

    if extra_df is not None and not extra_df.empty:
        df_use["_is_ext"] = False
        df_use["_pen"] = pen_keep
        ext = extra_df.copy()
        ext["_is_ext"] = True
        ext["_pen"] = 0
        # Ensure aligned columns
        for c in df_use.columns:
            if c not in ext.columns:
                ext[c] = np.nan
        df_comb = pd.concat([df_use, ext[df_use.columns]], ignore_index=True)
    else:
        df_use["_is_ext"] = False
        df_use["_pen"] = pen_keep
        df_comb = df_use

    if fee_mode == "050":
        # Convert 030->050 on net_ret & final mtm seg
        nrs = []
        mtms = []
        idx_5y = {d: i for i, d in enumerate(cal_5y)}
        for r in df_comb.itertuples(index=False):
            if bool(r.is_untrig):
                nrs.append(0.0)
                mtms.append(())
            else:
                r30 = float(r.net_ret)
                r50 = (1.0 + r30) / 0.9970 * 0.9950 - 1.0
                nrs.append(r50)
                mtms.append(pc.rebuild_truncated_mtm(r.mtm_use, str(r.exit_date)[:10], r50, idx_5y, str(r.buy_date)[:10]))
        df_comb["net_ret"] = nrs
        df_comb["mtm_use"] = mtms

    base_fn = p5.make_engine_s2c_rank_fn({"4to5_S120": 900, "4to5_114_119": 900})

    def _rk_fn(d: pd.DataFrame) -> np.ndarray:
        rk = np.asarray(base_fn(d), dtype=int)
        is_ext = d["_is_ext"].to_numpy(bool)
        pen = d["_pen"].to_numpy(int)
        return np.where(is_ext, extra_rank, rk + pen)

    return p5.run_priority_sim(df_comb, _rk_fn, cal_5y, allow_untrig=True)


def _resim_strategy_slot(st: str, df_in: pd.DataFrame) -> pd.DataFrame:
    """Re-run exact intra-strategy standalone single-slot deduplication on filtered passing candidates."""
    if df_in is None or df_in.empty:
        return pd.DataFrame()
    sub = df_in.copy()
    if st == "1to2":
        sub = sub.sort_values(["buy_date", "_sv", "code"], ascending=[True, False, True], kind="mergesort")
        taken_idx, fdt, fop = [], "", False
        for d2, grp in sub.groupby("buy_date", sort=True):
            if fdt == "" or d2 > fdt or (d2 == fdt and fop):
                top = grp.iloc[0]
                if bool(top["sim_ok"]) and bool(top["can_buy_hygiene"]):
                    taken_idx.append(top.name)
                    fdt, fop = str(top["exit_date"])[:10], bool(top["exit_at_open"])
        return sub.loc[taken_idx].copy().reset_index(drop=True) if taken_idx else sub.iloc[:0].copy()

    if st == "2to3":
        srt = sub.sort_values(["buy_date", "_sc_adj", "open_pct", "plate_sz", "code"], ascending=[True, False, True, True, True], kind="mergesort")
        t_idx, fdt, fhh = [], "", 0
        for r in srt.itertuples():
            if (not fdt) or (r.buy_date > fdt) or (r.buy_date == fdt and int(r.buy_hhmm) > fhh):
                t_idx.append(r.Index)
                fdt, fhh = str(r.exit_date)[:10], int(r.exit_hhmm)
        return srt.loc[t_idx].copy().reset_index(drop=True)

    if st == "3to4":
        pt = pd.to_numeric(sub["prio_tie"], errors="coerce").fillna(0.0).to_numpy(float)
        sub["_prio"] = sub["_sc_adj"].to_numpy(float) * 10.0 + pt * 0.1
        srt = sub.sort_values(["buy_date", "buy_hhmm", "_prio", "code"], ascending=[True, True, False, True], kind="mergesort")
        t_idx, fdt, fhh = [], "", 0
        for r in srt.itertuples():
            if (not fdt) or (r.buy_date > fdt) or (r.buy_date == fdt and int(r.buy_hhmm) > fhh):
                t_idx.append(r.Index)
                fdt, fhh = str(r.exit_date)[:10], int(r.exit_hhmm)
        return srt.loc[t_idx].copy().reset_index(drop=True)

    if st == "high":
        srt = sub.sort_values(["buy_date", "_sc_adj", "code"], ascending=[True, False, True], kind="mergesort")
        t_idx, fd, peo, cl, sk = [], "", False, 0, False
        for r in srt.itertuples():
            if fd == "" or r.buy_date > fd or (r.buy_date == fd and peo and (not bool(r.b_open_h))):
                if sk:
                    fd, peo = str(r.exit_date)[:10], bool(r.eo)
                    if float(r.net_ret) > 0.0:
                        sk, cl = False, 0
                    continue
                t_idx.append(r.Index)
                fd, peo = str(r.exit_date)[:10], bool(r.eo)
                is_cb = bool(r.v51_cb_loss) if "v51_cb_loss" in srt.columns else (float(r.net_ret) < -0.02)
                if is_cb:
                    cl += 1
                    sk = (cl >= 2)
                elif float(r.net_ret) > 0.0:
                    cl = 0
        return srt.loc[t_idx].copy().reset_index(drop=True)

    if st == "pry":
        b10 = pd.to_numeric(sub["bias10"], errors="coerce").fillna(0.0).to_numpy(float) if "bias10" in sub.columns else np.zeros(len(sub))
        sub["_bias10"] = b10
        srt = sub.sort_values(["buy_date", "_sc_adj", "_bias10", "code"], ascending=[True, False, True, True], kind="mergesort")
        t_idx, fdt = [], ""
        for r in srt.itertuples():
            if (not fdt) or (r.buy_date > fdt):
                t_idx.append(r.Index)
                fdt = str(r.exit_date)[:10]
        return srt.loc[t_idx].copy().reset_index(drop=True)

    if st == "20cm":
        srt = sub.sort_values(["buy_date", "_sc_adj", "code"], ascending=[True, False, True], kind="mergesort")
        t_idx, fd = [], ""
        for r in srt.itertuples():
            if (not fd) or (r.buy_date > fd):
                t_idx.append(r.Index)
                fd = str(r.exit_date)[:10]
        return srt.loc[t_idx].copy().reset_index(drop=True)

    return sub.reset_index(drop=True)


def build_arch_b_master(
    c_p2: dict,
    pools_ext_tags: dict[str, pd.DataFrame],
    df45_tagged: pd.DataFrame,
    ut_full_raw: pd.DataFrame,
    keep_fn: Callable[[pd.DataFrame], np.ndarray] | None,
    filter_ut: bool = True,
) -> pd.DataFrame:
    """
    Arch B: Apply filter to ALL raw candidates BEFORE intra-strategy daily top-1 &
    standalone single-slot dedup (`cm.sim_strategy` & `_sim_20cm_score_df`), then assemble 7-strategy master pool.
    """
    cfg = v22.CFG_V21
    cm = v22.eng.cm
    tpe = v22.eng.tpe
    o5 = c_p2["other5_variants"]
    sc20 = c_p2["sc20_aligned"]

    keep_cols = [
        "buy_date", "buy_hhmm", "exit_date", "exit_hhmm", "code", "name",
        "strategy", "tier", "score", "net_ret", "mtm_use", "is_untrig",
    ]
    parts = []
    trig_dts = {}

    for st in ["3to4", "high", "pry", "2to3", "1to2", "20cm"]:
        df = c_p2["pools_ext"][st].copy()
        rc, mc, _ = v22.eng._fee_cols("030", st)
        df["net_ret"] = df[rc]
        df["mtm_use"] = df[mc]
        mk_flt = np.asarray(keep_fn(pools_ext_tags[st]), dtype=bool) if keep_fn is not None else np.ones(len(df), dtype=bool)

        if st == "20cm":
            df_pre_in = df[mk_flt].copy()
            if not df_pre_in.empty:
                _, sl_pre76 = v22.eng.m1.sim_standalone("20cm", df_pre_in, np.zeros(len(df_pre_in)), cm20_thr=76.0)
                sl_pre = sl_pre76[(sl_pre76["buy_date"] < v22.eng.WF_START) & (sl_pre76["orig_score"] >= 82.0)].copy()
                sl_pre["score"] = sl_pre["orig_score"].astype(float)
            else:
                sl_pre = df.iloc[:0].copy()
            sv = np.where((df["buy_date"] >= v22.eng.WF_START) & mk_flt, sc20[cfg["s20"]], -999.0)
            sl_wf = v22.eng._sim_20cm_score_df(df, sv, float(cfg.get("s20_thr", 80.0)))
            if not sl_wf.empty:
                sl_wf["score"] = sl_wf["_sc_adj"].astype(float)
            sl = pd.concat([sl_pre, sl_wf], ignore_index=True)
            sl["tier"] = "20cm_S(>=82)"
        else:
            vkey = {"3to4": cfg["s34"], "2to3": cfg["s23"], "high": cfg["shi"], "pry": cfg["spr"], "1to2": cfg["s12"]}[st]
            if vkey == "base":
                _, sl = cm.sim_strategy(st, df, df["orig_score"].to_numpy(float), mask=mk_flt, wf_only=False)
                sc_col = sl["orig_score"].to_numpy(float) if not sl.empty else np.array([])
            else:
                vcfg = o5[st][vkey]
                base_m = np.ones(len(df), dtype=bool) if vcfg["mask"] is None else np.asarray(vcfg["mask"], dtype=bool)
                _, sl = cm.sim_strategy(st, df, vcfg["score"], mask=(base_m & mk_flt), wf_only=False)
                sc_col = (sl["_sc_adj"].to_numpy(float) if "_sc_adj" in sl.columns else sl["orig_score"].to_numpy(float)) if not sl.empty else np.array([])
            if not sl.empty:
                sl["score"] = [round(float(x), 1) for x in sc_col] if st == "1to2" else sc_col.astype(float)
                sl["tier"] = [tpe.assign_physical_tier(st, sc) for sc in sl["score"]]

        sl = sl[sl["buy_date"].between("2021-11-16", v22.eng.WF_END)].copy()
        sl["strategy"] = st
        sl["is_untrig"] = False
        trig_dts[st] = set(sl["buy_date"]) if not sl.empty else set()
        if not sl.empty:
            parts.append(sl[keep_cols])

    # 4to5
    df45 = df45_tagged.copy()
    if keep_fn is not None and not df45.empty:
        df45 = df45[np.asarray(keep_fn(df45), dtype=bool)].copy()
    if not df45.empty:
        parts.append(df45[keep_cols])

    # Untriggered waits
    ut_use = ut_full_raw.copy()
    if filter_ut and keep_fn is not None and not ut_use.empty:
        ut_use = ut_use[np.asarray(keep_fn(ut_use), dtype=bool)].copy()
    ut_parts = []
    for st_u in ("3to4", "high", "1to2"):
        sub_u = ut_use[(ut_use["strategy"] == st_u) & (~ut_use["buy_date"].isin(trig_dts.get(st_u, set())))].copy()
        thr_u = {"3to4": 90.0, "high": 88.0, "1to2": 0.0}[st_u]
        sub_u = sub_u[sub_u["score"] >= thr_u].sort_values(["buy_date", "score", "code"], ascending=[True, False, True]).groupby("buy_date", as_index=False).first()
        if not sub_u.empty:
            sub_u["tier"] = [tpe.assign_physical_tier(st_u, sc) for sc in sub_u["score"]]
            ut_parts.append(sub_u)
    if ut_parts:
        ut_df = pd.concat(ut_parts, ignore_index=True)
        ut_df["is_untrig"] = True
        ut_df["net_ret"] = 0.0
        ut_df["mtm_use"] = [() for _ in range(len(ut_df))]
        parts.append(ut_df[keep_cols])

    comb = pd.concat(parts, ignore_index=True)
    comb["buy_date"] = comb["buy_date"].astype(str).str[:10]
    comb["exit_date"] = comb["exit_date"].astype(str).str[:10]
    comb["buy_hhmm"] = pd.to_numeric(comb["buy_hhmm"], errors="coerce").fillna(925).astype(int)
    comb["exit_hhmm"] = pd.to_numeric(comb["exit_hhmm"], errors="coerce").fillna(1500).astype(int)
    comb["code"] = comb["code"].astype(str).str.zfill(6)
    comb["score"] = pd.to_numeric(comb["score"], errors="coerce").astype(float)
    comb["net_ret"] = pd.to_numeric(comb["net_ret"], errors="coerce").astype(float)
    comb["is_untrig"] = comb["is_untrig"].astype(bool)
    comb["bucket"] = [p5._assign_fine_bucket(r) for r in comb.itertuples(index=False)]
    comb["s2c_prio"] = comb["tier"].map(v22.eng.m1.S2C_MAP).fillna(999).astype(int)
    return comb.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. Holding-Position Early Exit / Slot-Freeing Simulator
# ---------------------------------------------------------------------------
def run_holding_swap_sim(
    master_df: pd.DataFrame,
    cal_5y: list[str],
    hold_bar_lu: dict,
    win_arr: np.ndarray,
    held_target_fn: Callable[[object], bool],
    entry_filter_fn: Callable[[pd.DataFrame], np.ndarray] | None,
    swap_mode: str,  # "uncond_open", "cond_mainline", "cond_mainline_0925only"
    mainline_cand_col: str,
    same_0925_reentry: bool = True,
    zt_shield: bool = True,
    fee_rt: float = 0.0030,
) -> dict:
    """
    Strictly causal day-by-day holding-position early-exit & slot-freeing simulator:
      - If holding `cur_hold` on day `dt` (`dt > cur_hold.buy_date`, `cur_hold.exit_date > dt` or (`== dt` and `exit_hhmm > 925`)),
        AND `win_arr[ti]` is True, AND `held_target_fn(cur_hold)` is True:
        * If `zt_shield` and prev day (`ti-1`) closed at limit-up (`is_zt`), do NOT early-exit!
        * If `cond_mainline`: check if day `dt` has at least one eligible mainline candidate (`is_untrig == False` and `mainline_cand_col == True` and `code != cur_hold.code`);
          for `cond_mainline_0925only`, require `buy_hhmm == 925` (or Tier-1 S-tier).
        * Execute exit at `dt 09:25` open ONLY if bar exists and `not is_yizi_dt` (cannot dump limit-down).
      - Once sold at `(dt, 925)`:
        * Recompute exact `dt 09:25` net return & truncate `mtm_use` cleanly.
        * Free slot at `dt 09:25` (`same_0925_reentry=True`: allow `>= 925` on `dt`; `False`: strictly `> 925`, i.e., intraday `dt` or `dt+1`).
    """
    idx_5y = {d: i for i, d in enumerate(cal_5y)}
    df = master_df.copy()
    if entry_filter_fn is not None:
        df = df[np.asarray(entry_filter_fn(df), dtype=bool)].copy()

    base_fn = p5.make_engine_s2c_rank_fn({"4to5_S120": 900, "4to5_114_119": 900})
    df["_rk"] = np.asarray(base_fn(df), dtype=int)
    df = df[df["_rk"] < 9000].sort_values(
        ["buy_date", "_rk", "score", "buy_hhmm", "code"],
        ascending=[True, True, False, True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    by_dt = {}
    for r in df.itertuples(index=False):
        by_dt.setdefault(r.buy_date, []).append(r)

    taken = []
    swaps = []
    cur_hold = None  # dict of active position
    cur_ed, cur_eh = "", 0

    for ti, dt in enumerate(cal_5y):
        grp = by_dt.get(dt, [])
        did_swap = False

        # Step 1: Check early exit on held position at `dt` 09:25
        if cur_hold is not None and (cur_ed > dt or (cur_ed == dt and cur_eh > 925)):
            if bool(win_arr[ti]) and dt > cur_hold["buy_date"] and held_target_fn(cur_hold):
                prev_dt = cal_5y[ti - 1]
                pb = hold_bar_lu.get((cur_hold["code"], prev_dt))
                cb = hold_bar_lu.get((cur_hold["code"], dt))
                can_sell = (pb is not None and cb is not None and np.isfinite(pb[1]) and pb[1] > 0 and np.isfinite(cb[0]) and cb[0] > 0 and (not cb[5]))
                zt_ok = True
                if zt_shield and pb is not None and bool(pb[3]):
                    zt_ok = False

                cond_ok = False
                if swap_mode == "uncond_open":
                    cond_ok = True
                elif swap_mode in ("cond_mainline", "cond_mainline_0925only"):
                    for cr in grp:
                        if bool(cr.is_untrig):
                            continue
                        if cr.code == cur_hold["code"]:
                            continue
                        if not bool(getattr(cr, mainline_cand_col)):
                            continue
                        if swap_mode == "cond_mainline_0925only" and int(cr.buy_hhmm) != 925:
                            continue
                        if (not same_0925_reentry) and int(cr.buy_hhmm) <= 925:
                            continue
                        cond_ok = True
                        break

                if can_sell and zt_ok and cond_ok:
                    # Exact 09:25 net return
                    cum_pre = 1.0
                    for tk, mult in (cur_hold["mtm_use"] or ()):
                        if int(tk) < ti:
                            cum_pre *= float(mult)
                    on_ratio = (cb[0] * cb[2]) / (pb[1] * pb[2])
                    new_nr = cum_pre * on_ratio * (1.0 - fee_rt) - 1.0
                    orig_nr = float(cur_hold["net_ret"])
                    orig_ed = cur_hold["exit_date"]
                    cur_hold["exit_date"] = dt
                    cur_hold["exit_hhmm"] = 925
                    cur_hold["net_ret"] = float(new_nr)
                    cur_hold["mtm_use"] = pc.rebuild_truncated_mtm(cur_hold["mtm_use"], dt, float(new_nr), idx_5y, cur_hold["buy_date"])
                    cur_ed, cur_eh = dt, 925 if same_0925_reentry else 926
                    # Actually for same_0925_reentry=True, allow >= 925! Use cur_eh = 924 when same_0925_reentry else 925
                    cur_eh = 924 if same_0925_reentry else 925
                    did_swap = True
                    swaps.append({
                        "swap_date": dt,
                        "sold_code": cur_hold["code"],
                        "sold_name": cur_hold["name"],
                        "sold_strat": cur_hold["strategy"],
                        "sold_buy_date": cur_hold["buy_date"],
                        "sold_orig_exit": orig_ed,
                        "sold_orig_ret_pct": round(orig_nr * 100.0, 2),
                        "sold_early_ret_pct": round(float(new_nr) * 100.0, 2),
                        "giveup_pct": round((float(new_nr) - orig_nr) * 100.0, 2),
                        "bought_code": "",
                        "bought_name": "",
                        "bought_strat": "",
                        "bought_ret_pct": np.nan,
                    })
                    cur_hold = None

        # Step 2: Normal entry (respecting freed slot `cur_ed, cur_eh`)
        for r in grp:
            if (not cur_ed) or (r.buy_date > cur_ed) or (r.buy_date == cur_ed and int(r.buy_hhmm) > cur_eh):
                if bool(r.is_untrig):
                    cur_hold = None
                    cur_ed, cur_eh = str(r.exit_date)[:10], int(r.exit_hhmm)
                else:
                    rec = r._asdict()
                    taken.append(rec)
                    cur_hold = rec
                    cur_ed, cur_eh = str(rec["exit_date"])[:10], int(rec["exit_hhmm"])
                    if did_swap and swaps and swaps[-1]["swap_date"] == dt:
                        swaps[-1]["bought_code"] = rec["code"]
                        swaps[-1]["bought_name"] = rec["name"]
                        swaps[-1]["bought_strat"] = rec["strategy"]
                        swaps[-1]["bought_ret_pct"] = round(float(rec["net_ret"]) * 100.0, 2)
                break

    T = len(cal_5y)
    day_mult = np.ones(T, dtype=float)
    for rec in taken:
        segs = rec["mtm_use"]
        if segs:
            for tk, mult in segs:
                if 0 <= int(tk) < T:
                    day_mult[int(tk)] *= float(mult)
        else:
            bi, ei = idx_5y.get(rec["buy_date"]), idx_5y.get(rec["exit_date"])
            if bi is not None and ei is not None and ei > bi:
                span = ei - bi + 1
                day_mult[bi : ei + 1] *= (1.0 + float(rec["net_ret"])) ** (1.0 / span)
    dr_5y = day_mult - 1.0
    tr_df = pd.DataFrame(taken)
    tr_nav = float(np.prod(1.0 + tr_df["net_ret"].to_numpy(float))) if not tr_df.empty else 1.0
    mtm_diff = abs(float(np.prod(day_mult)) - tr_nav)
    return {
        "trades_df": tr_df,
        "dr_5y": dr_5y,
        "swaps": swaps,
        "mtm_diff_5y": mtm_diff,
    }


# ---------------------------------------------------------------------------
# 3. Main Audit Pipeline
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    with open(f"{pc.CACHE_DIR}/pit_universe_full.pkl", "rb") as f:
        u = pickle.load(f)

    cal_5y = u["cal_5y"]
    win_df = u["win_df"]
    master_581 = u["master_581"]
    pass_parts = u["pass_parts"]
    ut_full_raw = u["ut_full_raw"]
    subopt_pools = u["subopt_pools"]
    hold_bar_lu = u["hold_bar_lu"]

    # Map window flags to date dictionaries & numpy arrays
    win_lu = win_df.set_index("date")
    csi300_5y = win_df["csi300_daily_ret"].fillna(0.0).to_numpy(float)
    csi1000_5y = win_df["csi1000_cc_ret"].fillna(0.0).to_numpy(float)
    ew_5y = win_df["alla_ew_daily_ret"].fillna(0.0).to_numpy(float)

    def _attach_win_cols(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for wcol in ["win_a_s1", "win_a_s1_75", "win_b_h60", "win_b_dyn", "win_c_20d", "win_c_60d"]:
            mp_w = win_lu[wcol].to_dict()
            out[wcol] = out["buy_date"].map(mp_w).fillna(False).to_numpy(bool)
        out["win_all_time"] = True
        return out

    raw_p5 = p5.load_p5_raw_assets()
    c_p2 = raw_p5["c_p2"]
    pools_ext_tags = {st: _attach_win_cols(dft) for st, dft in u["pools_ext_tags"].items()}

    master_581 = _attach_win_cols(master_581)
    pass_parts = {st: _attach_win_cols(dfp) for st, dfp in pass_parts.items()}
    ut_full_raw = _attach_win_cols(ut_full_raw)
    subopt_pools = {ks: _attach_win_cols(dfs) for ks, dfs in subopt_pools.items()}

    # 1) Verify Arch A & Arch B exact baseline parity
    sim_base_a = run_arch_a_sim(master_581, np.ones(len(master_581), dtype=bool), cal_5y)
    master_b_base = build_arch_b_master(c_p2, pools_ext_tags, pass_parts["4to5"], ut_full_raw, keep_fn=None)
    sim_base_b = p5.run_priority_sim(master_b_base, p5.make_engine_s2c_rank_fn({"4to5_S120": 900, "4to5_114_119": 900}), cal_5y, allow_untrig=True)
    assert len(sim_base_a["trades_df"]) == len(sim_base_b["trades_df"]) == 276
    assert abs(float(np.prod(1.0 + sim_base_a["dr_5y"])) - float(np.prod(1.0 + sim_base_b["dr_5y"]))) < 1e-3
    base_dr = sim_base_a["dr_5y"]
    base_tr = sim_base_a["trades_df"]
    base_eval = pc.eval_windows_full(base_tr, base_dr, cal_5y, csi300_5y, csi1000_5y, ew_5y)
    print(f"[Step2 Baseline Verified] n={base_eval['FULL_5Y']['n']}, 5Y={base_eval['FULL_5Y']['nav']:.4e}, "
          f"IS_2124={base_eval['IS_2124']['nav']:.2f}, OOS_2526={base_eval['OOS_2526']['nav']:.2f}, "
          f"MDD={base_eval['FULL_5Y']['daily_mdd_pct']}%, Sh={base_eval['FULL_5Y']['daily_sharpe']}", flush=True)

    # 2) Part A: Strategy-by-Strategy & Mainline Breakdown inside vs outside windows
    tr_tagged = base_tr.merge(
        master_581[~master_581["is_untrig"]].drop_duplicates(["strategy", "buy_date", "code"])[
            ["strategy", "buy_date", "code", "win_a_s1", "win_a_s1_75", "win_b_h60", "win_b_dyn", "win_c_20d", "win_c_60d",
             "m1_kpl_top3", "m1_kpl_top5", "m1_rd47_top5", "m1_rd47_sc65", "m1_union",
             "m2_tech_core", "m2_tech_growth", "m2_anti_old_cyc", "m2_tech_or_20cm",
             "m3_avoid_red_ind", "m3_avoid_red_micro", "m3_only_green"]
        ],
        on=["strategy", "buy_date", "code"],
        how="left",
    )
    pass_all_df = pd.concat(list(pass_parts.values()), ignore_index=True)

    bd_rows = []
    for src_nm, df_src in [("V22_Taken276", tr_tagged), ("PassAll_Raw", pass_all_df)]:
        for wcol in ["win_a_s1", "win_a_s1_75", "win_b_h60", "win_b_dyn", "win_c_20d", "win_c_60d"]:
            for regime_lbl, r_mask in [("INSIDE", df_src[wcol].to_numpy(bool)), ("OUTSIDE", ~df_src[wcol].to_numpy(bool))]:
                sub_r = df_src[r_mask]
                # Overall + per strategy
                for st_lbl, st_m in [("ALL7", np.ones(len(sub_r), dtype=bool))] + [(st, (sub_r["strategy"] == st).to_numpy(bool)) for st in ["1to2", "2to3", "3to4", "4to5", "high", "pry", "20cm"]]:
                    sr = sub_r[st_m]
                    rets = sr["net_ret"].to_numpy(float) if len(sr) else np.array([])
                    bd_rows.append({
                        "source": src_nm, "window": wcol, "regime": regime_lbl, "group_type": "strategy", "group_val": st_lbl,
                        "n": int(len(rets)),
                        "wr_pct": round(float((rets > 0).mean() * 100.0), 2) if len(rets) else 0.0,
                        "mean_pct": round(float(rets.mean() * 100.0), 2) if len(rets) else 0.0,
                        "med_pct": round(float(np.median(rets) * 100.0), 2) if len(rets) else 0.0,
                    })
                # Per mainline definition inside/outside
                for mcol in ["m1_kpl_top3", "m1_kpl_top5", "m1_rd47_top5", "m1_union", "m2_tech_core", "m2_tech_growth", "m2_anti_old_cyc", "m3_only_green"]:
                    for flag_v in [True, False]:
                        sr = sub_r[sub_r[mcol].to_numpy(bool) == flag_v]
                        rets = sr["net_ret"].to_numpy(float) if len(sr) else np.array([])
                        bd_rows.append({
                            "source": src_nm, "window": wcol, "regime": regime_lbl, "group_type": mcol, "group_val": str(flag_v),
                            "n": int(len(rets)),
                            "wr_pct": round(float((rets > 0).mean() * 100.0), 2) if len(rets) else 0.0,
                            "mean_pct": round(float(rets.mean() * 100.0), 2) if len(rets) else 0.0,
                            "med_pct": round(float(np.median(rets) * 100.0), 2) if len(rets) else 0.0,
                        })
    pd.DataFrame(bd_rows).to_csv(f"{pc.OUT_DIR}/regime_strategy_breakdown.csv", index=False)

    # 3) Part B: Empty-Slot / Entry-Side Filtering & Prioritization Grid
    # Prepare combined suboptimal pool
    subopt_all = pd.concat(list(subopt_pools.values()), ignore_index=True)

    WINDOWS_GRID = [
        ("A_S1", "win_a_s1"),
        ("A_S1_75", "win_a_s1_75"),
        ("B_H60", "win_b_h60"),
        ("B_Dyn", "win_b_dyn"),
        ("C_20d", "win_c_20d"),
        ("C_60d", "win_c_60d"),
        ("ALL_TIME", "win_all_time"),
    ]

    def _summarize_run(sim_res: dict, meta: dict) -> dict:
        tr = sim_res["trades_df"]
        ev = pc.eval_windows_full(tr, sim_res["dr_5y"], cal_5y, csi300_5y, csi1000_5y, ew_5y, base_dr_5y=base_dr)
        # Diff counts vs base_tr
        kb = {(r.buy_date, r.code, r.strategy) for r in base_tr.itertuples(index=False)}
        kn = {(r.buy_date, r.code, r.strategy) for r in tr.itertuples(index=False)} if not tr.empty else set()
        row = {**meta, "mtm_diff": round(float(sim_res["mtm_diff_5y"]), 9), "n_added": len(kn - kb), "n_removed": len(kb - kn)}
        for wn in ["FULL_5Y", "IS_2124", "OOS_2526", "IS_2123", "OOS_2426", "WF_2326", "Y2026"]:
            w = ev[wn]
            row[f"{wn}_n"] = w["n"]
            row[f"{wn}_wr"] = w["wr_pct"]
            row[f"{wn}_mean"] = w["mean_pct"]
            row[f"{wn}_ew_mean"] = w["date_ew_mean_pct"]
            row[f"{wn}_plr"] = w["plr"]
            row[f"{wn}_nav"] = w["nav"]
            row[f"{wn}_ex3"] = w["ex_top3_nav"]
            row[f"{wn}_ex5"] = w["ex_top5_nav"]
            row[f"{wn}_mdd"] = w["daily_mdd_pct"]
            row[f"{wn}_sh"] = w["daily_sharpe"]
            row[f"{wn}_cal"] = w["daily_calmar"]
            row[f"{wn}_ex300"] = w["excess_csi300_pp"]
            row[f"{wn}_ex1000"] = w["excess_csi1000_pp"]
            if w["paired"]:
                row[f"{wn}_p1"] = w["paired"]["paired_perm_p_1sided"]
        return row, ev

    ACTIONS_SPEC = [
        ("M1_KPL_Top3", "filter", lambda d: d["m1_kpl_top3"].to_numpy(bool)),
        ("M1_KPL_Top5", "filter", lambda d: d["m1_kpl_top5"].to_numpy(bool)),
        ("M1_KPL_Top5_1d", "filter", lambda d: d["m1_kpl_top5_1d"].to_numpy(bool)),
        ("M1_RD047_Top5", "filter", lambda d: d["m1_rd47_top5"].to_numpy(bool)),
        ("M1_RD047_Sc65", "filter", lambda d: d["m1_rd47_sc65"].to_numpy(bool)),
        ("M1_Union", "filter", lambda d: d["m1_union"].to_numpy(bool)),
        ("M1_PrioBoost", "boost", lambda d: d["m1_kpl_top5"].to_numpy(bool)),
        ("M2_TechCore", "filter", lambda d: d["m2_tech_core"].to_numpy(bool)),
        ("M2_TechGrowth", "filter", lambda d: d["m2_tech_growth"].to_numpy(bool)),
        ("M2_AntiOldCyc", "filter", lambda d: d["m2_anti_old_cyc"].to_numpy(bool)),
        ("M2_TechOr20cm", "filter", lambda d: d["m2_tech_or_20cm"].to_numpy(bool)),
        ("M2_PrioBoost", "boost", lambda d: d["m2_tech_growth"].to_numpy(bool)),
        ("M3_AvoidRedInd", "filter", lambda d: d["m3_avoid_red_ind"].to_numpy(bool)),
        ("M3_AvoidRedMicro", "filter", lambda d: d["m3_avoid_red_micro"].to_numpy(bool)),
        ("M3_OnlyGreen250", "filter", lambda d: d["m3_only_green"].to_numpy(bool)),
        ("M4_Ban_2to3", "filter", lambda d: (d["strategy"] != "2to3").to_numpy(bool)),
        ("M4_Ban_NonM1_2to3", "filter", lambda d: ((d["strategy"] != "2to3") | d["m1_kpl_top5"]).to_numpy(bool)),
        ("M4_Ban_NonM2_2to3", "filter", lambda d: ((d["strategy"] != "2to3") | d["m2_tech_growth"]).to_numpy(bool)),
        ("M4_HighElastOnly", "filter", lambda d: d["strategy"].isin(["3to4", "high", "4to5", "20cm"]).to_numpy(bool)),
        ("M4_No2to3_NoPry", "filter", lambda d: (~d["strategy"].isin(["2to3", "pry"])).to_numpy(bool)),
        ("M12_KPL5_and_Tech", "filter", lambda d: (d["m1_kpl_top5"] & d["m2_tech_growth"]).to_numpy(bool)),
        ("M12_KPL5_or_Tech", "filter", lambda d: (d["m1_kpl_top5"] | d["m2_tech_growth"]).to_numpy(bool)),
        ("M4_Relax_Subopt_M12", "relax_m12", None),
        ("M4_Relax_Subopt_M2", "relax_m2", None),
        ("M4_Relax_Subopt_LC80", "relax_lc80", None),
    ]

    entry_rows = []
    saved_ledgers = {"BASE": base_tr}

    # Add baseline row first
    base_row, _ = _summarize_run(sim_base_a, {"arch": "ArchA_Master581", "window": "BASE", "action": "V22_Baseline", "mode": "base"})
    entry_rows.append(base_row)

    for w_lbl, w_col in WINDOWS_GRID:
        for a_lbl, a_mode, fn_cond in ACTIONS_SPEC:
            if a_mode == "filter":
                def _keep(d: pd.DataFrame, wc=w_col, fc=fn_cond) -> np.ndarray:
                    in_w = d[wc].to_numpy(bool)
                    return (~in_w) | fc(d)

                # Arch A
                mk_a = _keep(master_581)
                sim_a = run_arch_a_sim(master_581, mk_a, cal_5y)
                r_a, _ = _summarize_run(sim_a, {"arch": "ArchA_Master581", "window": w_lbl, "action": a_lbl, "mode": a_mode})
                entry_rows.append(r_a)

                # Arch B
                mb = build_arch_b_master(c_p2, pools_ext_tags, pass_parts["4to5"], ut_full_raw, keep_fn=_keep, filter_ut=True)
                sim_b = p5.run_priority_sim(mb, p5.make_engine_s2c_rank_fn({"4to5_S120": 900, "4to5_114_119": 900}), cal_5y, allow_untrig=True)
                r_b, _ = _summarize_run(sim_b, {"arch": "ArchB_ReSimStrat", "window": w_lbl, "action": a_lbl, "mode": a_mode})
                entry_rows.append(r_b)

                if w_lbl in ("A_S1", "B_H60", "C_20d", "C_60d") and a_lbl in (
                    "M1_KPL_Top5", "M1_RD047_Top5", "M2_TechGrowth", "M2_TechCore", "M3_AvoidRedInd", "M3_OnlyGreen250",
                    "M4_Ban_2to3", "M4_Ban_NonM1_2to3", "M4_Ban_NonM2_2to3", "M4_HighElastOnly", "M12_KPL5_and_Tech",
                ):
                    saved_ledgers[f"ArchA|{w_lbl}|{a_lbl}"] = sim_a["trades_df"]
                    saved_ledgers[f"ArchB|{w_lbl}|{a_lbl}"] = sim_b["trades_df"]

            elif a_mode == "boost":
                # Keep all rows, add +500 penalty to non-mainline inside window (and skip non-mainline untriggered waits if mainline exists)
                in_w = master_581[w_col].to_numpy(bool)
                is_ml = fn_cond(master_581)
                pen = np.where(in_w & (~is_ml), 500, 0)
                sim_a = run_arch_a_sim(master_581, np.ones(len(master_581), dtype=bool), cal_5y, prio_penalty=pen)
                r_a, _ = _summarize_run(sim_a, {"arch": "ArchA_Master581", "window": w_lbl, "action": a_lbl, "mode": a_mode})
                entry_rows.append(r_a)
                if w_lbl in ("A_S1", "B_H60", "C_20d"):
                    saved_ledgers[f"ArchA|{w_lbl}|{a_lbl}"] = sim_a["trades_df"]

            else:
                # Suboptimal relaxation inside window at Pos6 (rank=950)
                if w_lbl == "ALL_TIME":
                    continue
                in_ws = subopt_all[w_col].to_numpy(bool)
                if a_mode == "relax_m12":
                    m_sub = in_ws & subopt_all["m1_kpl_top5"].to_numpy(bool) & subopt_all["m2_tech_growth"].to_numpy(bool)
                elif a_mode == "relax_m2":
                    m_sub = in_ws & subopt_all["m2_tech_growth"].to_numpy(bool)
                else:
                    m_sub = in_ws & subopt_all["m2_tech_growth"].to_numpy(bool) & (subopt_all["mcap_yi_t1"].fillna(0.0).to_numpy(float) >= 80.0)
                ext_df = subopt_all[m_sub].copy()
                sim_a = run_arch_a_sim(master_581, np.ones(len(master_581), dtype=bool), cal_5y, extra_df=ext_df, extra_rank=950)
                r_a, _ = _summarize_run(sim_a, {"arch": "ArchA_Master581", "window": w_lbl, "action": a_lbl, "mode": a_mode})
                entry_rows.append(r_a)

    entry_df = pd.DataFrame(entry_rows)
    entry_df.to_csv(f"{pc.OUT_DIR}/entry_filter_grid.csv", index=False)
    print(f"[Step2 Entry Grid DONE in {time.time() - t0:.1f}s] rows={len(entry_df)}", flush=True)

    # 4) Part C: Holding-Position Early Exit / Slot-Freeing Grid
    swap_rows = []
    SWAP_WINDOWS = [("A_S1", "win_a_s1"), ("B_H60", "win_b_h60"), ("B_Dyn", "win_b_dyn"), ("C_20d", "win_c_20d"), ("C_60d", "win_c_60d")]
    HELD_TARGETS = [
        ("NonM1_KPL5", lambda h: not bool(h["m1_kpl_top5"]), "m1_kpl_top5"),
        ("NonM2_TechGrowth", lambda h: not bool(h["m2_tech_growth"]), "m2_tech_growth"),
        ("Is_2to3", lambda h: str(h["strategy"]) == "2to3", "m2_tech_growth"),
        ("NonM2_2to3", lambda h: (str(h["strategy"]) == "2to3") and (not bool(h["m2_tech_growth"])), "m2_tech_growth"),
    ]
    SWAP_MODES = [
        ("UncondOpen_Same0925_ZTSh", "uncond_open", True, True, False),
        ("CondMainline_Same0925_ZTSh", "cond_mainline", True, True, False),
        ("CondMainline_After0925_ZTSh", "cond_mainline", False, True, False),
        ("CondMainline_Same0925_NoSh", "cond_mainline", True, False, False),
        ("Cond0925Only_Same0925_ZTSh", "cond_mainline_0925only", True, True, False),
        ("CondSwap_Plus_EntryFilter", "cond_mainline", True, True, True),
    ]

    for w_lbl, w_col in SWAP_WINDOWS:
        w_arr = win_df[w_col].to_numpy(bool)
        for ht_lbl, ht_fn, ml_col in HELD_TARGETS:
            for sm_lbl, sm_mode, same_925, zt_sh, do_ent_flt in SWAP_MODES:
                ent_fn = (lambda d, wc=w_col, mc=ml_col, ht=ht_lbl: (~d[wc].to_numpy(bool)) | ((d["strategy"] != "2to3").to_numpy(bool) if ht == "Is_2to3" else d[mc].to_numpy(bool))) if do_ent_flt else None
                s_res = run_holding_swap_sim(
                    master_581, cal_5y, hold_bar_lu, w_arr, ht_fn, ent_fn,
                    swap_mode=sm_mode, mainline_cand_col=ml_col, same_0925_reentry=same_925, zt_shield=zt_sh,
                )
                row_s, _ = _summarize_run(s_res, {
                    "window": w_lbl, "held_target": ht_lbl, "swap_mode": sm_lbl,
                    "n_swapped_out": len(s_res["swaps"]),
                    "n_swapped_in": sum(1 for x in s_res["swaps"] if x["bought_code"]),
                    "avg_sold_orig_pct": round(float(np.mean([x["sold_orig_ret_pct"] for x in s_res["swaps"]])), 2) if s_res["swaps"] else 0.0,
                    "avg_sold_early_pct": round(float(np.mean([x["sold_early_ret_pct"] for x in s_res["swaps"]])), 2) if s_res["swaps"] else 0.0,
                    "avg_giveup_pct": round(float(np.mean([x["giveup_pct"] for x in s_res["swaps"]])), 2) if s_res["swaps"] else 0.0,
                    "avg_bought_pct": round(float(np.nanmean([x["bought_ret_pct"] for x in s_res["swaps"]])), 2) if any(x["bought_code"] for x in s_res["swaps"]) else 0.0,
                })
                swap_rows.append(row_s)
                if sm_lbl in ("CondMainline_Same0925_ZTSh", "CondSwap_Plus_EntryFilter") and ht_lbl in ("NonM1_KPL5", "NonM2_TechGrowth", "Is_2to3"):
                    saved_ledgers[f"Swap|{w_lbl}|{ht_lbl}|{sm_lbl}"] = {"trades_df": s_res["trades_df"], "swaps": s_res["swaps"]}

    swap_df = pd.DataFrame(swap_rows)
    swap_df.to_csv(f"{pc.OUT_DIR}/holding_swap_grid.csv", index=False)
    print(f"[Step2 Holding Swap DONE in {time.time() - t0:.1f}s] rows={len(swap_df)}", flush=True)

    # 5) 50bps High-Slippage Stress Test on Baseline + Top & Representative Rules
    stress_specs = [
        ("BASE", "V22_Baseline", None),
        ("A_S1", "M1_KPL_Top5", lambda d: (~d["win_a_s1"].to_numpy(bool)) | d["m1_kpl_top5"].to_numpy(bool)),
        ("A_S1", "M2_TechGrowth", lambda d: (~d["win_a_s1"].to_numpy(bool)) | d["m2_tech_growth"].to_numpy(bool)),
        ("A_S1", "M4_Ban_2to3", lambda d: (~d["win_a_s1"].to_numpy(bool)) | (d["strategy"] != "2to3").to_numpy(bool)),
        ("A_S1", "M4_Ban_NonM2_2to3", lambda d: (~d["win_a_s1"].to_numpy(bool)) | (d["strategy"] != "2to3").to_numpy(bool) | d["m2_tech_growth"].to_numpy(bool)),
        ("B_H60", "M4_Ban_2to3", lambda d: (~d["win_b_h60"].to_numpy(bool)) | (d["strategy"] != "2to3").to_numpy(bool)),
        ("B_H60", "M2_TechGrowth", lambda d: (~d["win_b_h60"].to_numpy(bool)) | d["m2_tech_growth"].to_numpy(bool)),
        ("C_20d", "M4_Ban_2to3", lambda d: (~d["win_c_20d"].to_numpy(bool)) | (d["strategy"] != "2to3").to_numpy(bool)),
        ("C_20d", "M2_TechGrowth", lambda d: (~d["win_c_20d"].to_numpy(bool)) | d["m2_tech_growth"].to_numpy(bool)),
        ("C_60d", "M2_TechGrowth", lambda d: (~d["win_c_60d"].to_numpy(bool)) | d["m2_tech_growth"].to_numpy(bool)),
    ]
    stress_rows = []
    for w_lbl, a_lbl, fn_k in stress_specs:
        mk = np.ones(len(master_581), dtype=bool) if fn_k is None else fn_k(master_581)
        sim50 = run_arch_a_sim(master_581, mk, cal_5y, fee_mode="050")
        ev50 = pc.eval_windows_full(sim50["trades_df"], sim50["dr_5y"], cal_5y, csi300_5y, csi1000_5y, ew_5y)
        stress_rows.append({
            "window": w_lbl, "action": a_lbl, "fee_bps": 50,
            "FULL_5Y_n": ev50["FULL_5Y"]["n"], "FULL_5Y_nav": ev50["FULL_5Y"]["nav"],
            "FULL_5Y_mdd": ev50["FULL_5Y"]["daily_mdd_pct"], "FULL_5Y_sh": ev50["FULL_5Y"]["daily_sharpe"],
            "IS_2124_nav": ev50["IS_2124"]["nav"], "OOS_2526_nav": ev50["OOS_2526"]["nav"],
            "Y2026_nav": ev50["Y2026"]["nav"],
        })
    pd.DataFrame(stress_rows).to_csv(f"{pc.OUT_DIR}/slippage_050_stress.csv", index=False)

    with open(f"{pc.CACHE_DIR}/selected_ledgers.pkl", "wb") as f:
        pickle.dump(saved_ledgers, f)

    summary = {
        "baseline": base_eval,
        "entry_grid_rows": len(entry_df),
        "swap_grid_rows": len(swap_df),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(f"{pc.OUT_DIR}/audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(v22.sanitize_json(summary), f, indent=2, ensure_ascii=False)
    print(f"[Step2 ALL DONE in {time.time() - t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
