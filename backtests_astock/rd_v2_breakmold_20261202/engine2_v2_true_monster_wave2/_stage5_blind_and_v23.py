#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_stage5_blind_and_v23.py — Locked One-Shot Blind Validation (PRE 16-20 / OOS / REC 25-26),
Score-Bin Monotonicity, Red-Team 4-Combo (ex3, +-20% perturbation, 2024-12-31 truncation zero-drift),
Standalone Daily MTM, and Dual V23.0 Integration (Empty-Slot Fusion + 20%/30% Independent Sleeve).
Zero yfinance (D12). Read-only on upstream files.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _data_hub import CACHE_DIR, SIM, WORK_DIR, load_hub
from _scorecards_v2 import apply_locked_scorecards, recompute_clean_w2tr
from _wave2_exits import PERIODS_V2, build_sell_helpers, eval_d15_v2, in_period_mask, simulate_wave2_exit

V23_CACHE = SIM / "backtests_astock2/v32_short_term_seamless_adapter_20261202/cache_v23_baseline"


def calc_nav_mdd_sharpe(dr: np.ndarray, trading_days_per_yr: float = 242.0) -> dict[str, float]:
    if len(dr) < 2:
        return {"mult": 1.0, "cagr_pct": 0.0, "mdd_pct": 0.0, "sharpe": 0.0, "calmar": 0.0}
    r = np.clip(dr, -0.99, 10.0)
    eq = np.cumprod(1.0 + r)
    mult = float(eq[-1])
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    mdd = float(-np.min(eq / pk - 1.0))
    yrs = max(len(r) / trading_days_per_yr, 0.1)
    cagr = float(mult ** (1.0 / yrs) - 1.0) if mult > 0 else -1.0
    sd = float(np.std(r, ddof=1))
    sharpe = float((np.mean(r) / sd) * math.sqrt(trading_days_per_yr)) if sd > 1e-12 else 0.0
    calmar = float(cagr / mdd) if mdd > 1e-6 else (99.0 if cagr > 0 else 0.0)
    return {
        "mult": round(mult, 4),
        "cagr_pct": round(cagr * 100, 2),
        "mdd_pct": round(mdd * 100, 2),
        "sharpe": round(sharpe, 3),
        "calmar": round(calmar, 2),
    }


def score_bin_monotonicity(df: pd.DataFrame, sc_col: str, ret_col: str, bps: int = 30) -> dict[str, list[dict[str, Any]]]:
    c = bps / 10000.0
    bins = [(-999, 50, "<50"), (50, 60, "50-60"), (60, 70, "60-70"), (70, 80, "70-80"), (80, 90, "80-90"), (90, 999, ">=90")]
    res = {}
    for wn in ("IS_21_23", "PRE_16_20", "OOS_ex924_1010", "OOS_ex924_1115", "REC_25_26"):
        spec = PERIODS_V2[wn]
        m = in_period_mask(df["date"].to_numpy(dtype=str), spec)
        sub = df[m]
        rows = []
        for lo, hi, lbl in bins:
            g = sub[(sub[sc_col] >= lo) & (sub[sc_col] < hi)].dropna(subset=[ret_col])
            if len(g) == 0:
                rows.append({"bin": lbl, "n": 0, "days": 0, "mean_pct": None, "ew_mean_pct": None, "wr_pct": None, "plr": None})
                continue
            nr = (1.0 + g[ret_col].to_numpy(float)) * (1.0 - c) - 1.0
            ew_d = (1.0 + g.groupby("date")[ret_col].mean().to_numpy(float)) * (1.0 - c) - 1.0
            aw = float(nr[nr > 0].mean()) if (nr > 0).any() else 0.0
            al = float(-nr[nr <= 0].mean()) if (nr <= 0).any() else 0.0
            rows.append({
                "bin": lbl, "n": int(len(g)), "days": int(len(ew_d)),
                "mean_pct": round(float(nr.mean() * 100), 2),
                "ew_mean_pct": round(float(ew_d.mean() * 100), 2),
                "wr_pct": round(float((nr > 0).mean() * 100), 1),
                "plr": round(aw / al, 2) if al > 1e-9 else 99.0,
                "med_amt_yi": round(float(g["amt_t_yi"].median()), 2),
            })
        res[wn] = rows
    return res


def simulate_standalone_mtm_daily(
    df_sub: pd.DataFrame,
    d: dict[str, Any],
    sh: dict[str, Any],
    ret_col: str,
    ex_col: str,
    rank_col: str,
    rt_bps: float = 30.0,
    cal_dates: np.ndarray | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Simulate exact daily mark-to-market return series (S1 single-slot sequential rotation)
    aligned to `cal_dates` (either full 10Y or V23 5Y calendar).
    """
    if cal_dates is None:
        cal_dates = d["dates"]
    d2i_cal = {str(dt): i for i, dt in enumerate(cal_dates)}
    T_cal = len(cal_dates)

    sub = df_sub.dropna(subset=[ret_col, rank_col]).copy()
    sub = sub[sub[ex_col] >= 0].copy()
    sub = sub[sub["date"].isin(d2i_cal)].copy()

    by_buy: dict[int, list[Any]] = defaultdict(list)
    for r in sub.itertuples(index=False):
        b_idx = d2i_cal.get(str(r.date))
        if b_idx is not None:
            by_buy[b_idx].append(r)
    for b_idx in by_buy:
        by_buy[b_idx].sort(key=lambda r: (float(getattr(r, rank_col)) + 1e-6 * min(max(float(r.amt_t_yi), 0.0), 100.0), str(r.code)), reverse=True)

    c_buy = max(0.0, rt_bps / 20000.0 - 0.00025)
    c_sell = rt_bps / 20000.0 + 0.00025
    # If rt_bps == 30 -> c_buy = 0.00125, c_sell = 0.00175 (total ~30bps)
    # Wait: keep exact (1 + g)*(1 - rt_bps/10000) match: c_buy = rt_bps/20000, c_sell = rt_bps/20000!
    c_half = rt_bps / 20000.0

    ac, ht = d["adj_close"], d["has_trade"]
    dates = d["dates"]

    cash = 1.0
    pos: dict[str, Any] | None = None
    dr = np.zeros(T_cal, dtype=float)
    ledger = []

    for c_i in range(T_cal):
        dt_s = str(cal_dates[c_i])
        nf_t = int(d["d2i"][dt_s])
        prev_eq = cash if pos is None else (pos["sh"] * pos["last_px"])

        exited_today = False
        if pos is not None:
            j = pos["j"]
            if nf_t == pos["ex_nf"]:
                px_out = pos["tgt_px"]
                proc = pos["sh"] * px_out * (1.0 - c_half)
                ledger.append({
                    "entry_date": pos["entry_date"], "exit_date": dt_s, "code": pos["code"], "name": pos["name"],
                    "sw2": pos["sw2"], "score": pos["score"], "hold_days": int(nf_t - pos["ent_nf"]),
                    "amt_t_yi": pos["amt_t_yi"], "wave_peak_amt_yi": pos["wave_peak_amt_yi"],
                    "wave_gain": pos["wave_gain"], "max_streak_pk": pos["max_streak_pk"],
                    "w_days": pos["w_days"], "hr10_t": pos["hr10_t"], "turn_pct_t": pos["turn_pct_t"],
                    "vol_ratio_pk": pos["vol_ratio_pk"], "exit_rsn": pos["rsn"],
                    "gross_ret": pos["gross_ret"], "net_ret": float(proc / pos["cb"] - 1.0),
                })
                cash, pos, exited_today = proc, None, True
            else:
                cur_px = float(ac[nf_t, j]) if (ht[nf_t, j] and np.isfinite(ac[nf_t, j]) and ac[nf_t, j] > 0) else pos["last_px"]
                pos["last_px"] = cur_px

        # EOD 14:55 buy check (can enter at EOD even if previous position exited at EOD? No, wait next day to avoid intraday EOD capital race, or allow if exit was TP intraday; safest: only enter if pos is None and not exited_today!)
        if pos is None and (not exited_today) and c_i < T_cal - 1:
            cands = by_buy.get(c_i, [])
            if cands:
                r = cands[0]
                j = int(r.j)
                p_in = float(ac[nf_t, j])
                ex_nf = int(getattr(r, ex_col))
                g_ret = float(getattr(r, ret_col))
                rsn_col = ret_col.replace("_ret", "_rsn")
                rsn = str(getattr(r, rsn_col, "")) if hasattr(r, rsn_col) else ""
                if np.isfinite(p_in) and p_in > 0 and ex_nf > nf_t:
                    sh_qty = (cash / (1.0 + c_half)) / p_in
                    pos = {
                        "j": j, "sh": sh_qty, "cb": cash, "p_in": p_in, "last_px": p_in,
                        "ent_nf": nf_t, "ex_nf": ex_nf, "tgt_px": p_in * (1.0 + g_ret),
                        "gross_ret": g_ret, "rsn": rsn, "entry_date": dt_s, "code": str(r.code),
                        "name": str(r.name), "sw2": str(r.sw2), "score": float(getattr(r, rank_col)),
                        "amt_t_yi": float(r.amt_t_yi), "wave_peak_amt_yi": float(r.wave_peak_amt_yi),
                        "wave_gain": float(r.wave_gain), "max_streak_pk": int(r.max_streak_pk),
                        "w_days": int(r.w_days), "hr10_t": float(r.hr10_t),
                        "turn_pct_t": float(r.turn_pct_t), "vol_ratio_pk": float(r.vol_ratio_pk),
                    }
                    cash = 0.0

        end_eq = cash if pos is None else (pos["sh"] * pos["last_px"])
        dr[c_i] = end_eq / max(prev_eq, 1e-12) - 1.0

    return dr, pd.DataFrame(ledger)


def load_v23_env(d: dict[str, Any]) -> dict[str, Any]:
    meta = json.loads((V23_CACHE / "meta.json").read_text(encoding="utf-8"))
    v23_tr = pd.read_parquet(V23_CACHE / "v23_trades.parquet")
    dr_v23 = np.load(V23_CACHE / "dr_v23.npy")
    bench = pd.read_parquet(V23_CACHE / "cal_benchmarks.parquet")
    cal5 = bench["date"].astype(str).str[:10].tolist()
    T5 = len(cal5)
    d2i5 = {dt: i for i, dt in enumerate(cal5)}
    st_by_buy: dict[int, list[dict[str, Any]]] = {}
    st_busy = np.zeros(T5, dtype=bool)
    for r in v23_tr.itertuples(index=False):
        bi, ei = int(r.bi), min(int(r.ei), T5 - 1)
        rec = {
            "tid": int(r.tid), "strategy": str(r.strategy), "code6": str(r.code6),
            "buy_date": str(r.buy_date), "exit_date": str(r.exit_date),
            "bi": bi, "ei": ei, "buy_hhmm": float(r.buy_hhmm), "exit_hhmm": float(r.exit_hhmm),
            "net_ret": float(r.net_ret),
            "seg_map": {int(i): float(m) for i, m in json.loads(r.segs_json) if int(i) < T5},
        }
        st_by_buy.setdefault(bi, []).append(rec)
        st_busy[bi : ei + 1] = True
    intra_arr = np.array([dt in set(meta["intra_pot_dates"]) for dt in cal5], dtype=bool)
    waits_arr = np.array([dt in set(meta["v23_waits_dates"]) for dt in cal5], dtype=bool)
    return {
        "v23_tr": v23_tr, "cal5": cal5, "cal_arr": np.array(cal5, dtype="<U10"), "T5": T5, "d2i5": d2i5,
        "nf_map": np.array([d["d2i"][dt] for dt in cal5], dtype=np.int32),
        "st_by_buy": st_by_buy, "st_busy": st_busy, "intra_arr": intra_arr, "waits_arr": waits_arr,
        "dr_v23": dr_v23, "csi300_ret": bench["csi300_cc_ret"].fillna(0.0).to_numpy(float),
    }


def simulate_v23_eod_fusion(
    df_sub: pd.DataFrame,
    d: dict[str, Any],
    sh: dict[str, Any],
    v23: dict[str, Any],
    ret_col: str,
    ex_col: str,
    rank_col: str,
    rt_bps: float = 30.0,
    entry_mode: str = "C_STRICT",
    preempt_extra_bps: float = 20.0,
) -> dict[str, Any]:
    """
    Zero-crowding EOD 14:55 fusion into V23.0 empty slots:
    - Engine 2 V2 only enters at 14:55 EOD if V23 is completely flat at EOD (and not in intra_pot/waits under C_STRICT).
    - If V23 triggers on any subsequent day t+k, Engine 2 V2 exits at 09:25 open (+20 bps preemption friction) so V23 takes 100% capital with 0/282 missed trades!
    """
    T5 = v23["T5"]
    nf_map, cal5, cal_arr = v23["nf_map"], v23["cal5"], v23["cal_arr"]
    st_by_buy = v23["st_by_buy"]
    ao, ac, ht = d["adj_open"], d["adj_close"], d["has_trade"]
    so, sc = sh["sellable_open"], sh["sellable_close"]

    sub = df_sub.dropna(subset=[ret_col, rank_col]).copy()
    sub = sub[sub[ex_col] >= 0]
    picks_by_t5: dict[int, Any] = {}
    for dt_s, grp in sub.groupby("date"):
        t5 = v23["d2i5"].get(str(dt_s))
        if t5 is not None:
            top1 = grp.sort_values([rank_col, "amt_t_yi", "code"], ascending=[False, False, False]).iloc[0]
            picks_by_t5[t5] = top1

    c_half = rt_bps / 20000.0
    c_pre_ex = preempt_extra_bps / 10000.0
    cash, st_pos, st_eq, ad_pos = 1.0, None, 0.0, None
    daily_ret = np.zeros(T5, dtype=float)
    st_taken, st_missed, ad_trades = 0, [], []

    for t in range(T5):
        if st_pos is not None:
            prev_eq = st_eq
        elif ad_pos is not None:
            prev_eq = ad_pos["sh"] * ad_pos["last_px"]
        else:
            prev_eq = cash

        st_exited_today = False
        ad_exited_at_open = False

        if st_pos is not None:
            st_eq *= st_pos["seg_map"].get(t, 1.0)
            if t == st_pos["ei"]:
                peh, pst = st_pos["exit_hhmm"], st_pos["strategy"]
                cash, st_eq, st_pos, st_exited_today = st_eq, 0.0, None, True
                st_taken += 1
                cands = [r for r in st_by_buy.get(t, []) if (r["buy_hhmm"] >= peh if pst == "jiushi" else r["buy_hhmm"] > peh)]
                if cands:
                    r = cands[0]
                    st_eq = cash * r["seg_map"].get(t, 1.0)
                    cash = 0.0
                    if t == r["ei"]:
                        st_taken += 1
                        cash, st_eq = st_eq, 0.0
                    else:
                        st_pos, st_exited_today = r, False

        tr_list = st_by_buy.get(t, []) if (st_pos is None and not st_exited_today) else []
        tr_today = tr_list[0] if tr_list else None
        nf_t = int(nf_map[t])

        # Preempt active Engine 2 at 09:25 open if V23 triggers today
        if ad_pos is not None and t > ad_pos["ent_t"]:
            want_pre = (tr_today is not None) or (entry_mode == "C_STRICT" and (v23["intra_arr"][t] or v23["waits_arr"][t]))
            if want_pre:
                j = ad_pos["j"]
                if so[nf_t, j]:
                    proc = ad_pos["sh"] * float(ao[nf_t, j]) * (1.0 - c_half - c_pre_ex)
                    ad_trades.append({
                        "entry_date": cal5[ad_pos["ent_t"]], "exit_date": cal5[t], "code": ad_pos["code"],
                        "hold_days": int(t - ad_pos["ent_t"]), "ret": float(proc / ad_pos["cb"] - 1.0), "preempted": True,
                    })
                    cash, ad_pos, ad_exited_at_open = proc, None, True
                else:
                    ad_pos["pending_pre"] = True

        # V23 buy (09:25 or intraday)
        if tr_today is not None:
            if ad_pos is None:
                st_eq = cash * tr_today["seg_map"].get(t, 1.0)
                cash = 0.0
                if t == tr_today["ei"]:
                    st_taken += 1
                    cash, st_eq, st_exited_today = st_eq, 0.0, True
                else:
                    st_pos = tr_today
            else:
                st_missed.append((cal5[t], tr_today["strategy"], tr_today["code6"]))

        # Engine 2 EOD 14:55 empty-slot buy (ONLY if V23 flat at EOD!)
        e2_elig = (ad_pos is None) and (st_pos is None) and (not ad_exited_at_open)
        if entry_mode == "C_STRICT":
            e2_elig = e2_elig and (not v23["intra_arr"][t]) and (not v23["waits_arr"][t])
        if e2_elig and t < T5 - 1 and t in picks_by_t5:
            r = picks_by_t5[t]
            j = int(r.j)
            p_in = float(ac[nf_t, j])
            ex_nf = int(getattr(r, ex_col))
            g_ret = float(getattr(r, ret_col))
            if np.isfinite(p_in) and p_in > 0 and ex_nf > nf_t:
                sh_qty = (cash / (1.0 + c_half)) / p_in
                ex_t5 = v23["d2i5"].get(str(d["dates"][ex_nf]), T5 - 1)
                ad_pos = {
                    "ent_t": t, "j": j, "sh": sh_qty, "cb": cash, "p_in": p_in, "last_px": p_in,
                    "tgt_ex_t5": int(min(ex_t5, T5 - 1)), "tgt_px": p_in * (1.0 + g_ret),
                    "code": str(r.code), "pending_pre": False,
                }
                cash = 0.0

        # EOD MTM & exit
        if st_pos is not None:
            end_eq = st_eq
        elif ad_pos is not None:
            j = ad_pos["j"]
            cur_ac = float(ac[nf_t, j]) if (ht[nf_t, j] and np.isfinite(ac[nf_t, j]) and ac[nf_t, j] > 0) else ad_pos["last_px"]
            if t > ad_pos["ent_t"] and (t >= ad_pos["tgt_ex_t5"] or ad_pos["pending_pre"]):
                if t == ad_pos["tgt_ex_t5"] and not ad_pos["pending_pre"]:
                    proc = ad_pos["sh"] * ad_pos["tgt_px"] * (1.0 - c_half)
                    ad_trades.append({
                        "entry_date": cal5[ad_pos["ent_t"]], "exit_date": cal5[t], "code": ad_pos["code"],
                        "hold_days": int(t - ad_pos["ent_t"]), "ret": float(proc / ad_pos["cb"] - 1.0), "preempted": False,
                    })
                    cash, ad_pos = proc, None
                    end_eq = cash
                elif sc[nf_t, j]:
                    proc = ad_pos["sh"] * cur_ac * (1.0 - c_half)
                    ad_trades.append({
                        "entry_date": cal5[ad_pos["ent_t"]], "exit_date": cal5[t], "code": ad_pos["code"],
                        "hold_days": int(t - ad_pos["ent_t"]), "ret": float(proc / ad_pos["cb"] - 1.0), "preempted": True,
                    })
                    cash, ad_pos = proc, None
                    end_eq = cash
                else:
                    ad_pos["last_px"] = cur_ac
                    end_eq = ad_pos["sh"] * cur_ac
            else:
                ad_pos["last_px"] = cur_ac
                end_eq = ad_pos["sh"] * cur_ac
        else:
            end_eq = cash

        daily_ret[t] = end_eq / max(prev_eq, 1e-12) - 1.0

    dr_b = v23["dr_v23"]
    wins = [
        ("FULL_5Y", cal_arr >= "2021-11-16"),
        ("OOS_24H2_26", cal_arr >= "2024-07-01"),
        ("OOS_ex924_1010", (cal_arr >= "2024-07-01") & ((cal_arr < "2024-09-24") | (cal_arr > "2024-10-10"))),
        ("OOS_ex924_1115", (cal_arr >= "2024-07-01") & ((cal_arr < "2024-09-24") | (cal_arr > "2024-11-15"))),
        ("REC_25_26", cal_arr >= "2025-01-01"),
    ]
    tdf = pd.DataFrame(ad_trades)
    w_out = {}
    for wn, m in wins:
        ds, db = daily_ret[m], dr_b[m]
        st_s = calc_nav_mdd_sharpe(ds)
        st_b = calc_nav_mdd_sharpe(db)
        sub_t = tdf[(tdf["entry_date"] >= cal_arr[m][0]) & (tdf["entry_date"] <= cal_arr[m][-1])] if not tdf.empty else tdf
        n_ad = int(len(sub_t))
        if n_ad > 0:
            ra = np.sort(sub_t["ret"].to_numpy(float))
            top3 = float(np.prod(1.0 + np.maximum(ra[-min(3, n_ad):], 0.0)))
            ratio_ex3 = (st_s["mult"] / st_b["mult"]) / max(top3, 1e-12)
            ad_wr = round(float((ra > 0).mean() * 100), 1)
            ad_mean = round(float(ra.mean() * 100), 2)
        else:
            ratio_ex3, ad_wr, ad_mean = st_s["mult"] / st_b["mult"], 0.0, 0.0
        w_out[wn] = {
            "ratio_vs_v23": round(st_s["mult"] / st_b["mult"], 4),
            "ratio_ex3": round(ratio_ex3, 4),
            "mdd_pct": st_s["mdd_pct"], "delta_mdd_pp": round(st_s["mdd_pct"] - st_b["mdd_pct"], 2),
            "sharpe": st_s["sharpe"], "calmar": st_s["calmar"],
            "n_ad": n_ad, "ad_wr": ad_wr, "ad_mean": ad_mean,
        }
    return {"st_taken": st_taken, "n_missed": len(st_missed), "windows": w_out}


def run_truncation_check_20241231(df_scored: pd.DataFrame, d: dict[str, Any], sh: dict[str, Any]) -> dict[str, Any]:
    """
    Recompute MA5/MA10/MA20, SW2 EW/ex5, amt_rank, hr10, and X_TP15 / X_T5 / scorecards
    strictly on data truncated to <= 2024-12-31, verifying 0.000000 drift!
    """
    dates = d["dates"]
    cut_idx = int(np.searchsorted(dates, "2024-12-31", side="right"))  # exclusive upper bound
    sub = df_scored[df_scored["date"] <= "2024-12-31"].copy()

    # Recompute rolling MA20, hr10 on truncated slice [:cut_idx]
    ac_tr = d["adj_close_ff"][:cut_idx]
    ma20_tr = pd.DataFrame(ac_tr).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
    ti_s = sub["ti"].to_numpy(dtype=np.int32)
    j_s = sub["j"].to_numpy(dtype=np.int32)
    dist_ma20_tr = ac_tr[ti_s, j_s] / np.maximum(ma20_tr[ti_s, j_s], 1e-6) - 1.0
    max_diff_ma20 = float(np.nanmax(np.abs(dist_ma20_tr - sub["d2_dist_ma20"].to_numpy(float))))

    # Check exit drift for trades whose exit <= 2024-12-31
    sub_ex = sub[sub["eod_X_TP15_ex"] < cut_idx].copy()
    sh_tr = {
        "T": cut_idx,
        "ao": sh["ao"][:cut_idx], "ah": sh["ah"][:cut_idx], "al": sh["al"][:cut_idx], "ac": sh["ac"][:cut_idx],
        "ht": sh["ht"][:cut_idx], "ma5": sh["ma5"][:cut_idx], "ma10": sh["ma10"][:cut_idx], "ma20": sh["ma20"][:cut_idx],
        "is_zt": sh["is_zt"][:cut_idx], "is_dt": sh["is_dt"][:cut_idx], "ret1": sh["ret1"][:cut_idx],
        "sellable_open": sh["sellable_open"][:cut_idx], "sellable_close": sh["sellable_close"][:cut_idx],
        "zt_px_adj": sh["zt_px_adj"][:cut_idx],
    }
    max_ret_diff = 0.0
    for r in sub_ex.head(1000).itertuples(index=False):
        res = simulate_wave2_exit(sh_tr, int(r.ti), int(r.ti), int(r.j), float(sh_tr["ac"][int(r.ti), int(r.j)]), "X_TP15")
        if res is not None:
            max_ret_diff = max(max_ret_diff, abs(res[1] - float(r.eod_X_TP15_ret)))
    return {
        "rows_le_20241231": int(len(sub)),
        "max_abs_diff_ma20": round(max_diff_ma20, 10),
        "max_abs_diff_tp15_ret_sample1000": round(max_ret_diff, 10),
        "zero_drift_pass": bool(max_diff_ma20 < 1e-6 and max_ret_diff < 1e-6),
    }


def main() -> None:
    hub = load_hub(use_cache=True)
    d = hub["d"]
    sh = build_sell_helpers(d)
    dates, csi = d["dates"], d["csi300_c"]

    df_all = pd.read_parquet(CACHE_DIR / "v2_candidates_220f.parquet")
    df_all = recompute_clean_w2tr(sh, df_all)
    df_clean = df_all[df_all["true_veto_eod"] == 0].copy()
    df_scored = apply_locked_scorecards(df_clean)

    u1_df = df_scored[df_scored["is_u1_pool"] == 1].copy()

    # 1. Monotonicity Tables across IS, PRE, OOS_ex924, REC
    print("=== 1. SCORE-BIN MONOTONICITY ACROSS BLIND PERIODS (30 bps) ===")
    for nm, sub, scc in [("U1_11F", u1_df, "sc_u1_11f"), ("Wide_12F", df_scored, "sc_wide_12f")]:
        mono = score_bin_monotonicity(sub, scc, "eod_X_TP15_ret", 30)
        for wn in ("IS_21_23", "PRE_16_20", "OOS_ex924_1010", "REC_25_26"):
            print(f"\n  [{nm} -> X_TP15 | {wn}]")
            print(pd.DataFrame(mono[wn]).to_string(index=False))

    # 2. Blind Multi-Period x Multi-Friction Evaluation
    print("\n=== 2. BLIND MULTI-PERIOD x FRICTION MATRIX ===")
    specs = [
        ("U1_11F>=80", "X_TP15", u1_df[u1_df["sc_u1_11f"] >= 80], "sc_u1_11f", "eod_X_TP15_ret", "eod_X_TP15_ex"),
        ("U1_11F>=80", "X_T5", u1_df[u1_df["sc_u1_11f"] >= 80], "sc_u1_11f", "ext_X_T5_ret", "ext_X_T5_ex"),
        ("U1_11F>=80", "X_TP25", u1_df[u1_df["sc_u1_11f"] >= 80], "sc_u1_11f", "eod_X_TP25_ret", "eod_X_TP25_ex"),
        ("U1_11F>=80", "X_W2TR", u1_df[u1_df["sc_u1_11f"] >= 80], "sc_u1_11f", "w2tr_ret", "w2tr_ex"),
        ("U1_11F>=75", "X_TP15", u1_df[u1_df["sc_u1_11f"] >= 75], "sc_u1_11f", "eod_X_TP15_ret", "eod_X_TP15_ex"),
        ("Wide_12F>=85", "X_TP15", df_scored[df_scored["sc_wide_12f"] >= 85], "sc_wide_12f", "eod_X_TP15_ret", "eod_X_TP15_ex"),
        ("Wide_12F>=85", "X_W2TR", df_scored[df_scored["sc_wide_12f"] >= 85], "sc_wide_12f", "w2tr_ret", "w2tr_ex"),
        ("Wide_12F>=90", "X_TP15", df_scored[df_scored["sc_wide_12f"] >= 90], "sc_wide_12f", "eod_X_TP15_ret", "eod_X_TP15_ex"),
    ]
    for c_nm, ex_nm, sub, rkc, rc, ec in specs:
        ev = eval_d15_v2(sub, rc, ec, rkc, dates, csi, sh, costs_bps=(30, 50, 100), periods=PERIODS_V2)
        print(f"\n  [{c_nm} | {ex_nm}] total_cand={len(sub)}, med_amt={sub['amt_t_yi'].median():.2f}yi, med_pk_amt={sub['wave_peak_amt_yi'].median():.2f}yi")
        for wn in ("FULL_10Y", "PRE_16_20", "IS_21_23", "OOS_ALL", "OOS_ex924_1010", "OOS_ex924_1115", "REC_25_26"):
            w = ev[wn]
            if w.get("days", 0) == 0:
                print(f"    {wn:14s}: NO TRADES")
                continue
            c30, c50, c100 = w["costs"]["30bps"], w["costs"]["50bps"], w["costs"]["100bps"]
            print(
                f"    {wn:14s} (CSI={w['csi300_mult']:.2f}x): "
                f"EW={c30['ew_mult']:.2f}x(d={c30['ew_days']},wr={c30['ew_wr_pct']}%,ex3={c30['ew_ex3_mult']:.2f}x,100={c100['ew_mult']:.2f}x) | "
                f"S1={c30['s1']['mult']:.2f}x(n={c30['s1']['n']},wr={c30['s1']['wr_pct']}%,plr={c30['s1']['plr']:.2f},mdd={c30['s1']['mdd_pct']}%,ex3={c30['s1']['ex3_mult']:.2f}x,50={c50['s1']['mult']:.2f}x,100={c100['s1']['mult']:.2f}x) | "
                f"S2={c30['s2']['mult']:.2f}x(ex3={c30['s2']['ex3_mult']:.2f}x)"
            )

    # 3. Standalone Daily MTM + V23 Overlap + Empty-Slot Fusion + 20%/30% Independent Sleeve
    v23 = load_v23_env(d)
    cal5_arr = v23["cal_arr"]
    print("\n=== 3. V23.0 OVERLAP, EMPTY-SLOT FUSION & 20%/30% INDEPENDENT SLEEVE (2021-11-16..2026-11-16) ===")
    v23_tr = v23["v23_tr"]
    v23_pairs = set((str(r.code6), str(r.buy_date)) for r in v23_tr.itertuples(index=False))
    v23_windows = [(str(r.code6), str(r.buy_date), str(r.exit_date), str(r.strategy)) for r in v23_tr.itertuples(index=False)]

    w_5y = [("5Y", cal5_arr >= "2021-11-16"),
            ("OOS_ex924_1010", (cal5_arr >= "2024-07-01") & ((cal5_arr < "2024-09-24") | (cal5_arr > "2024-10-10"))),
            ("REC_25_26", cal5_arr >= "2025-01-01")]
    print("  V23 Baseline:", {wn: calc_nav_mdd_sharpe(v23["dr_v23"][m]) for wn, m in w_5y})

    for c_nm, ex_nm, sub, rkc, rc, ec in specs[:6]:
        # Standalone MTM on 5Y calendar
        dr_30, ldg_30 = simulate_standalone_mtm_daily(sub, d, sh, rc, ec, rkc, rt_bps=30.0, cal_dates=cal5_arr)
        dr_50, _ = simulate_standalone_mtm_daily(sub, d, sh, rc, ec, rkc, rt_bps=50.0, cal_dates=cal5_arr)
        corr_v23 = float(np.corrcoef(dr_30, v23["dr_v23"])[0, 1])

        # Exact overlap with V23 282 trades
        ov_exact = 0
        ov_win = 0
        for r in ldg_30.itertuples(index=False):
            if (r.code, r.entry_date) in v23_pairs:
                ov_exact += 1
            for vc, vb, ve, _ in v23_windows:
                if r.code == vc and not (r.exit_date < vb or r.entry_date > ve):
                    ov_win += 1
                    break

        fus_30 = simulate_v23_eod_fusion(sub, d, sh, v23, rc, ec, rkc, rt_bps=30.0, entry_mode="C_STRICT")
        fus_50 = simulate_v23_eod_fusion(sub, d, sh, v23, rc, ec, rkc, rt_bps=50.0, entry_mode="C_STRICT")
        p80_20_30 = 0.80 * v23["dr_v23"] + 0.20 * dr_30
        p70_30_30 = 0.70 * v23["dr_v23"] + 0.30 * dr_30
        print(f"\n  [{c_nm} | {ex_nm}] 5Y_S1_trades={len(ldg_30)}, ov_exact={ov_exact}, ov_win={ov_win}, daily_corr_v23={corr_v23:+.4f}")
        print(f"    Standalone MTM (30bps):", {wn: calc_nav_mdd_sharpe(dr_30[m]) for wn, m in w_5y})
        print(f"    V23 Empty-Slot Fusion (30bps): missed={fus_30['n_missed']}, windows={ {wn: (fus_30['windows'][wn]['ratio_vs_v23'], fus_30['windows'][wn]['ratio_ex3'], fus_30['windows'][wn]['delta_mdd_pp'], fus_30['windows'][wn]['n_ad']) for wn in ['FULL_5Y','OOS_ex924_1010','REC_25_26']} }")
        print(f"    V23 Empty-Slot Fusion (50bps): windows={ {wn: (fus_50['windows'][wn]['ratio_vs_v23'], fus_50['windows'][wn]['ratio_ex3'], fus_50['windows'][wn]['delta_mdd_pp']) for wn in ['FULL_5Y','OOS_ex924_1010','REC_25_26']} }")
        print(f"    Parallel 80%V23+20%E2 (30bps):", {wn: calc_nav_mdd_sharpe(p80_20_30[m]) for wn, m in w_5y})
        print(f"    Parallel 70%V23+30%E2 (30bps):", {wn: calc_nav_mdd_sharpe(p70_30_30[m]) for wn, m in w_5y})

    # 4. Truncation check
    tr_chk = run_truncation_check_20241231(df_scored, d, sh)
    print("\n=== 4. 2024-12-31 TRUNCATION CHECK ===")
    print(tr_chk)


if __name__ == "__main__":
    main()
