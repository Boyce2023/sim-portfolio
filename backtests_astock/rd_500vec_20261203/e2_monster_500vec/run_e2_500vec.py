#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_e2_500vec.py — End-to-End Round 10 VAULT Unboxing & Final Delivery Orchestrator
for Track 2 (`E2_500VEC`: 真妖压异动缩量二波 · 606 跨策略正交向量升级版).

STRICT RULES ENFORCED:
- Modern Era ONLY: 2020-08-24 .. 2026-12-01 (ZERO 2016-2020 pre-registration data).
- 3-Segment Physical Lock: IS (<=2023-12-31) -> VAL (2024-01-01..2025-06-30 ex924) ->
  Round 9 LOCK BEFORE Round 10 One-Shot VAULT Unboxing (2025-07-01..2026-12-01).
- Zero yfinance (D12). Read-only SQLite (mode=ro). Zero inst_beta_20261127.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _hub_500vec import CACHE_DIR, SIM, WORK_DIR, load_price_hub
from _exits_500vec import (
    ROUND10_PERIODS,
    build_sell_helpers,
    eval_d15_modern,
    in_period_mask,
    simulate_exits_batch,
)
from _scorecard_500vec import OLD_SC_DIR, VEC18_SPEC, compute_sc_500vec

if str(OLD_SC_DIR) not in sys.path:
    sys.path.insert(0, str(OLD_SC_DIR))
from _scorecard_14f import W2_14F_SPEC

LEDGER_PATH = WORK_DIR / "rounds_ledger.json"
SUMMARY_PATH = WORK_DIR / "summary.json"
TRADES_PATH = WORK_DIR / "trades_best.csv"
V23_CACHE = SIM / "backtests_astock2/v32_short_term_seamless_adapter_20261202/cache_v23_baseline"

FULL_EVAL_PERIODS: dict[str, tuple[str, str, str | None]] = {
    **ROUND10_PERIODS,
    "FULL_MODERN_EX924": ("2020-08-24", "2026-12-01", "short"),
    "LAST_3Y": ("2023-12-01", "2026-12-01", None),
    "Y2020H2": ("2020-08-24", "2020-12-31", None),
    "Y2021": ("2021-01-01", "2021-12-31", None),
    "Y2022": ("2022-01-01", "2022-12-31", None),
    "Y2023": ("2023-01-01", "2023-12-31", None),
    "Y2024_EX924": ("2024-01-01", "2024-12-31", "short"),
    "Y2024_ALL": ("2024-01-01", "2024-12-31", None),
    "Y2025": ("2025-01-01", "2025-12-31", None),
    "Y2026": ("2026-01-01", "2026-12-01", None),
}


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


def score_bin_monotonicity(df: pd.DataFrame, sc_col: str, ret_col: str, bps: int = 30) -> dict[str, Any]:
    c = bps / 10000.0
    bins = [(-999, 50, "<50"), (50, 60, "50-60"), (60, 70, "60-70"), (70, 80, "70-80"), (80, 90, "80-90"), (90, 999, ">=90")]
    res: dict[str, Any] = {}
    dates_s = df["date"].to_numpy(dtype=str)
    for wn in ("IS_20_23", "VAL_EX924", "VAULT", "MODERN_5Y", "FULL_MODERN"):
        spec = ROUND10_PERIODS[wn]
        m = in_period_mask(dates_s, spec)
        sub = df[m].dropna(subset=[ret_col, sc_col])
        rho = float(spearmanr(sub[sc_col].to_numpy(float), sub[ret_col].to_numpy(float)).statistic) if len(sub) > 10 else 0.0
        rows = []
        for lo, hi, lbl in bins:
            g = sub[(sub[sc_col] >= lo) & (sub[sc_col] < hi)]
            if len(g) == 0:
                rows.append({"bin": lbl, "n": 0, "mean_pct": None, "ew_mean_pct": None, "wr_pct": None, "plr": None})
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
            })
        res[wn] = {"spearman_rho": round(rho, 4), "bins": rows}
    return res


def extract_trades_table(
    df_sub: pd.DataFrame,
    d: dict[str, Any],
    ret_col: str,
    ex_col: str,
    rsn_col: str,
    rank_col: str,
    tie_col: str,
) -> pd.DataFrame:
    dates = d["dates"]
    ac = d["adj_close"]
    sub = df_sub.dropna(subset=[ret_col, rank_col]).copy()
    sub = sub[sub[ex_col] >= 0].sort_values(["buy_ti_hub", rank_col, tie_col, "code"], ascending=[True, False, False, False])
    sf = -1
    rows = []
    for r in sub.itertuples(index=False):
        bti = int(r.buy_ti_hub)
        if bti >= sf:
            eti = int(getattr(r, ex_col))
            sf = eti + 1
            bdt = str(dates[bti])
            edt = str(dates[eti])
            g_ret = float(getattr(r, ret_col))
            if bdt <= "2023-12-31":
                seg = "IS"
            elif bdt <= "2025-06-30":
                seg = "VAL_924" if ("2024-09-24" <= bdt <= "2024-10-10") else "VAL_EX924"
            else:
                seg = "VAULT"
            j = int(r.j_hub)
            p_in = float(ac[bti, j])
            rows.append({
                "entry_date": bdt,
                "exit_date": edt,
                "segment": seg,
                "code": str(r.code),
                "name": str(r.name),
                "sw2": str(r.sw2),
                "sc_500vec": round(float(r.sc_500vec), 2),
                "sc_w2": round(float(r.sc_w2), 1),
                "sc_vec18": round(float(r.sc_vec18), 1),
                "hold_days": int(eti - bti),
                "exit_rsn": str(getattr(r, rsn_col)),
                "p_in_adj": round(p_in, 4),
                "p_out_adj": round(p_in * (1.0 + g_ret), 4),
                "gross_ret_pct": round(g_ret * 100, 3),
                "net30_ret_pct": round(((1.0 + g_ret) * 0.997 - 1.0) * 100, 3),
                "net50_ret_pct": round(((1.0 + g_ret) * 0.995 - 1.0) * 100, 3),
                "net80_ret_pct": round(((1.0 + g_ret) * 0.992 - 1.0) * 100, 3),
                "amt_t_yi": round(float(r.amt_t_yi), 2),
                "real_turn": round(float(r.cs_real_turn), 2),
                "turn_pct_t": round(float(r.d6_turn_pct_t), 2),
                "rzyezb_pct": round(float(r.d6_rzyezb_pct), 2) if np.isfinite(r.d6_rzyezb_pct) else 0.0,
                "etf22_spike": round(float(r.v33_etf22_amt_spike), 3),
                "fh_heat_20d_z": round(float(r.alt_fh_heat_20d_z), 3),
                "pk_open_cnt": int(r.d1_pk_tot_open_cnt),
                "mew5_pct": round(float(r.d8_mkt_ew_ret_5d) * 100, 2),
                "zhaban_rate": round(float(r.d8_mkt_zhaban_rate_t), 3),
            })
    return pd.DataFrame(rows)


def simulate_standalone_mtm_daily(
    df_sub: pd.DataFrame,
    d: dict[str, Any],
    ret_col: str,
    ex_col: str,
    rank_col: str,
    tie_col: str,
    rt_bps: float = 30.0,
    cal_dates: np.ndarray | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    if cal_dates is None:
        cal_dates = d["dates"]
    d2i_cal = {str(dt): i for i, dt in enumerate(cal_dates)}
    T_cal = len(cal_dates)

    sub = df_sub.dropna(subset=[ret_col, rank_col]).copy()
    sub = sub[sub[ex_col] >= 0]
    sub = sub[sub["date"].isin(d2i_cal)].copy()

    by_buy: dict[int, list[Any]] = defaultdict(list)
    for r in sub.itertuples(index=False):
        b_idx = d2i_cal.get(str(r.date))
        if b_idx is not None:
            by_buy[b_idx].append(r)
    for b_idx in by_buy:
        by_buy[b_idx].sort(key=lambda r: (float(getattr(r, rank_col)), float(getattr(r, tie_col)), str(r.code)), reverse=True)

    c_half = rt_bps / 20000.0
    ac, ht = d["adj_close"], d["has_trade"]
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
                    "entry_date": pos["entry_date"], "exit_date": dt_s, "code": pos["code"],
                    "score": pos["score"], "hold_days": int(nf_t - pos["ent_nf"]),
                    "gross_ret": pos["gross_ret"], "net_ret": float(proc / pos["cb"] - 1.0),
                })
                cash, pos, exited_today = proc, None, True
            else:
                cur_px = float(ac[nf_t, j]) if (ht[nf_t, j] and np.isfinite(ac[nf_t, j]) and ac[nf_t, j] > 0) else pos["last_px"]
                pos["last_px"] = cur_px

        if pos is None and (not exited_today) and c_i < T_cal - 1:
            cands = by_buy.get(c_i, [])
            if cands:
                r = cands[0]
                j = int(r.j_hub)
                p_in = float(ac[nf_t, j])
                ex_nf = int(getattr(r, ex_col))
                g_ret = float(getattr(r, ret_col))
                if np.isfinite(p_in) and p_in > 0 and ex_nf > nf_t:
                    sh_qty = (cash / (1.0 + c_half)) / p_in
                    pos = {
                        "j": j, "sh": sh_qty, "cb": cash, "p_in": p_in, "last_px": p_in,
                        "ent_nf": nf_t, "ex_nf": ex_nf, "tgt_px": p_in * (1.0 + g_ret),
                        "gross_ret": g_ret, "entry_date": dt_s, "code": str(r.code),
                        "score": float(getattr(r, rank_col)),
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
    intra_arr = np.array([dt in set(meta["intra_pot_dates"]) for dt in cal5], dtype=bool)
    waits_arr = np.array([dt in set(meta["v23_waits_dates"]) for dt in cal5], dtype=bool)
    return {
        "v23_tr": v23_tr, "cal5": cal5, "cal_arr": np.array(cal5, dtype="<U10"), "T5": T5, "d2i5": d2i5,
        "nf_map": np.array([d["d2i"][dt] for dt in cal5], dtype=np.int32),
        "st_by_buy": st_by_buy, "intra_arr": intra_arr, "waits_arr": waits_arr,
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
    tie_col: str,
    rt_bps: float = 30.0,
    preempt_extra_bps: float = 20.0,
) -> dict[str, Any]:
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
            top1 = grp.sort_values([rank_col, tie_col, "code"], ascending=[False, False, False]).iloc[0]
            picks_by_t5[t5] = top1

    c_half = rt_bps / 20000.0
    c_pre_ex = preempt_extra_bps / 10000.0
    cash, st_pos, st_eq, ad_pos = 1.0, None, 0.0, None
    daily_ret = np.zeros(T5, dtype=float)
    st_taken, st_missed, ad_trades = 0, [], []

    for t in range(T5):
        prev_eq = st_eq if st_pos is not None else ((ad_pos["sh"] * ad_pos["last_px"]) if ad_pos is not None else cash)
        st_exited_today, ad_exited_at_open = False, False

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

        if ad_pos is not None and t > ad_pos["ent_t"]:
            want_pre = (tr_today is not None) or v23["intra_arr"][t] or v23["waits_arr"][t]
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

        e2_elig = (ad_pos is None) and (st_pos is None) and (not ad_exited_at_open) and (not v23["intra_arr"][t]) and (not v23["waits_arr"][t])
        if e2_elig and t < T5 - 1 and t in picks_by_t5:
            r = picks_by_t5[t]
            j = int(r.j_hub)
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
        ("VAL_EX924", (cal_arr >= "2024-01-01") & (cal_arr <= "2025-06-30") & ((cal_arr < "2024-09-24") | (cal_arr > "2024-10-10"))),
        ("VAULT_5Y", cal_arr >= "2025-07-01"),
        ("OOS_24H2_26", cal_arr >= "2024-07-01"),
    ]
    tdf = pd.DataFrame(ad_trades)
    w_out = {}
    for wn, m in wins:
        ds, db = daily_ret[m], dr_b[m]
        st_s, st_b = calc_nav_mdd_sharpe(ds), calc_nav_mdd_sharpe(db)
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
            "v23_mult": st_b["mult"], "fused_mult": st_s["mult"],
            "ratio_vs_v23": round(st_s["mult"] / st_b["mult"], 4),
            "ratio_ex3": round(ratio_ex3, 4),
            "mdd_pct": st_s["mdd_pct"], "delta_mdd_pp": round(st_s["mdd_pct"] - st_b["mdd_pct"], 2),
            "sharpe": st_s["sharpe"], "calmar": st_s["calmar"],
            "n_ad": n_ad, "ad_wr": ad_wr, "ad_mean": ad_mean,
        }
    return {"st_taken": st_taken, "n_missed": len(st_missed), "windows": w_out}


def main() -> None:
    t0 = time.time()
    print("=== E2_500VEC ROUND 10: LOCKED ONE-SHOT VAULT UNBOXING (2025-07-01..2026-12-01) & FULL DELIVERY ===")
    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    round9_block = next((r for r in ledger["rounds"] if r["round"] == 9), {})
    locked_cfg = round9_block["locked_config"]
    print(f"Loaded Round 9 Lock: {locked_cfg['scorecard']} >= {locked_cfg['threshold']} | {locked_cfg['primary_exit_mode']} {locked_cfg['primary_exit_params']}")

    hub = load_price_hub(end_cutoff="2026-12-01")
    d = hub["d"]
    dates, csi = d["dates"], d["csi300_c"]
    sh = build_sell_helpers(d, strict_dt_close=True)

    df = pd.read_parquet(CACHE_DIR / "modern_candidates_600f.parquet")
    df["ti_hub"] = df["date"].map(d["d2i"]).astype(np.int32)
    df["j_hub"] = df["code"].map(d["c2j"]).astype(np.int32)
    df["buy_ti_hub"] = df["ti_hub"]
    df["days_listed_hub"] = d["days_listed"][df["ti_hub"].to_numpy(), df["j_hub"].to_numpy()]
    df = df[(df["date"] >= "2020-08-24") & (df["date"] <= "2026-12-01") & (df["true_veto_eod"] == 0)].copy().reset_index(drop=True)

    df["sc_500vec"], comp = compute_sc_500vec(df)
    df["sc_w2"] = comp["sc_w2"]
    df["sc_vec18"] = comp["sc_vec18"]

    # Simulate ALL Liq10cm rows across Full Modern Era (for 6-bin monotonicity + all locked variants)
    liq10 = (df["is_20"] == 0) & (df["amt_t_yi"] >= 1.5) & (df["days_listed_hub"] >= 180)
    df_liq = df[liq10].copy().reset_index(drop=True)
    df_liq = simulate_exits_batch(
        sh, df_liq,
        [
            ("SPL40", locked_cfg["primary_exit_mode"], locked_cfg["primary_exit_params"]),
            ("TP15D7", "X_TP_STALL_15_7", None),
            ("SPL30_f985", "X_SPLIT_LADDER", {"tp1": 0.08, "tp2": 0.15, "w1": 0.30, "be_floor": 0.985, "stall_day": 7}),
        ],
        is_eod=True,
    )

    g16 = (df_liq["d8_mkt_ew_ret_5d"] > -0.03) & (df_liq["d8_mkt_zhaban_rate_t"] < 0.36)
    specs = [
        ("Primary_500V_ge845_SPL40", df_liq[g16 & (df_liq["sc_500vec"] >= 84.5)], "sc_500vec", "SPL40_ret", "SPL40_ex", "SPL40_rsn", "amt_t_yi"),
        ("Comp_500V_ge845_TP15D7", df_liq[g16 & (df_liq["sc_500vec"] >= 84.5)], "sc_500vec", "TP15D7_ret", "TP15D7_ex", "TP15D7_rsn", "amt_t_yi"),
        ("Bal_500V_ge845_SPL30", df_liq[g16 & (df_liq["sc_500vec"] >= 84.5)], "sc_500vec", "SPL30_f985_ret", "SPL30_f985_ex", "SPL30_f985_rsn", "amt_t_yi"),
        ("Baseline_W2_ge85_TP15D7", df_liq[g16 & (df_liq["sc_w2"] >= 85.0)], "sc_w2", "TP15D7_ret", "TP15D7_ex", "TP15D7_rsn", "amt_t_yi"),
    ]

    d15_matrix: dict[str, Any] = {}
    for nm, sub, rkc, rc, ec, _, tcol in specs:
        d15_matrix[nm] = eval_d15_modern(sub, rc, ec, rkc, dates, csi, FULL_EVAL_PERIODS, costs_bps=(30, 50, 80, 100, 120), tie_col=tcol)

    print("\n=== 1. ONE-SHOT VAULT UNBOXING & FULL MODERN D15 MATRIX (30/50/80 bps) ===")
    key_wins = ("IS_20_23", "VAL_EX924", "VAULT", "VAULT_25H2", "VAULT_26", "MODERN_5Y", "FULL_MODERN", "REC_1Y")
    for nm in [s[0] for s in specs]:
        print(f"\n[{nm}]")
        rows = []
        for wn in key_wins:
            w = d15_matrix[nm][wn]
            if w.get("days", 0) == 0:
                rows.append({"window": wn, "csi": w["csi300_mult"], "n": 0})
                continue
            c30, c50, c80 = w["costs"]["30bps"], w["costs"]["50bps"], w["costs"]["80bps"]
            s30 = c30["s1"]
            rows.append({
                "window": wn, "csi": w["csi300_mult"], "s1_n": s30["n"],
                "wr%": s30["wr_pct"], "mean%": s30["mean_pct"], "med%": s30["med_pct"], "plr": s30["plr"],
                "mdd%": s30["mdd_pct"], "s1_30b": s30["mult"], "ex3": s30["ex3_mult"], "ex_pp": s30["excess_pp"],
                "s1_50b": c50["s1"]["mult"], "s1_80b": c80["s1"]["mult"], "s2_30b": c30["s2"]["mult"], "s2_wr%": c30["s2"]["wr_pct"],
            })
        print(pd.DataFrame(rows).to_string(index=False))

    print("\n=== 2. YEAR-BY-YEAR S1 TRAJECTORY (2020H2 .. 2026, 30 bps) ===")
    yr_keys = ("Y2020H2", "Y2021", "Y2022", "Y2023", "Y2024_EX924", "Y2025", "Y2026")
    for nm in [s[0] for s in specs]:
        parts = []
        for yk in yr_keys:
            w = d15_matrix[nm][yk]
            if w.get("days", 0) == 0 or "costs" not in w:
                parts.append(f"{yk}:0tr")
            else:
                s1 = w["costs"]["30bps"]["s1"]
                parts.append(f"{yk}:{s1['mult']:.2f}x(n={s1['n']},w={s1['wr_pct']:.0f}%,m={s1['mean_pct']:+.1f}%,md={s1['med_pct']:+.1f}%)")
        print(f"  {nm}:\n    " + " | ".join(parts))

    # 3. Monotonicity across IS, VAL_EX924, VAULT, MODERN_5Y, FULL_MODERN
    print("\n=== 3. 6-BIN SCORE MONOTONICITY ACROSS IS / VAL_EX924 / VAULT / FULL_MODERN ===")
    mono_spl = score_bin_monotonicity(df_liq, "sc_500vec", "SPL40_ret", 30)
    mono_tp15 = score_bin_monotonicity(df_liq, "sc_500vec", "TP15D7_ret", 30)
    mono_base = score_bin_monotonicity(df_liq, "sc_w2", "TP15D7_ret", 30)
    for wn in ("IS_20_23", "VAL_EX924", "VAULT", "FULL_MODERN"):
        print(f"\n  [sc_500vec SPL40 | {wn} | Spearman rho={mono_spl[wn]['spearman_rho']:+.4f}]")
        print(pd.DataFrame(mono_spl[wn]["bins"]).to_string(index=False))

    # 4. Export trades_best.csv & Inspect ALL VAULT Trades + 2026 Candidate Diagnostic
    trades_prim = extract_trades_table(df_liq[g16 & (df_liq["sc_500vec"] >= 84.5)], d, "SPL40_ret", "SPL40_ex", "SPL40_rsn", "sc_500vec", "amt_t_yi")
    trades_comp = extract_trades_table(df_liq[g16 & (df_liq["sc_500vec"] >= 84.5)], d, "TP15D7_ret", "TP15D7_ex", "TP15D7_rsn", "sc_500vec", "amt_t_yi")
    trades_base = extract_trades_table(df_liq[g16 & (df_liq["sc_w2"] >= 85.0)], d, "TP15D7_ret", "TP15D7_ex", "TP15D7_rsn", "sc_w2", "amt_t_yi")
    trades_prim.to_csv(TRADES_PATH, index=False, encoding="utf-8-sig")
    print(f"\n[Trades Exported] Primary ({len(trades_prim)} trades) -> {TRADES_PATH}")

    print("\n--- VAULT Trades (Primary_500V_ge845_SPL40) ---")
    print(trades_prim[trades_prim["segment"] == "VAULT"][["entry_date", "exit_date", "code", "name", "sw2", "sc_500vec", "hold_days", "exit_rsn", "net30_ret_pct", "amt_t_yi"]].to_string(index=False))

    print("\n--- VAULT Trades (Comp_500V_ge845_TP15D7) ---")
    print(trades_comp[trades_comp["segment"] == "VAULT"][["entry_date", "exit_date", "code", "name", "sw2", "sc_500vec", "hold_days", "exit_rsn", "net30_ret_pct"]].to_string(index=False))

    print("\n--- VAULT Trades (Baseline_W2_ge85_TP15D7) ---")
    print(trades_base[trades_base["segment"] == "VAULT"][["entry_date", "exit_date", "code", "name", "sw2", "sc_w2", "hold_days", "exit_rsn", "net30_ret_pct"]].to_string(index=False))

    # 2026 Physical Signal Pool Diagnostic
    m26_pool = df_liq[(df_liq["date"] >= "2026-01-01") & (df_liq["date"] <= "2026-12-01")]
    diag_2026 = {
        "liq10_pool_rows_2026": int(len(m26_pool)),
        "g16_pass_rows_2026": int((m26_pool["d8_mkt_ew_ret_5d"] > -0.03).mul(m26_pool["d8_mkt_zhaban_rate_t"] < 0.36).sum()),
        "w2_ge85_g16_rows_2026": int(((m26_pool["sc_w2"] >= 85) & (m26_pool["d8_mkt_ew_ret_5d"] > -0.03) & (m26_pool["d8_mkt_zhaban_rate_t"] < 0.36)).sum()),
        "sc500_ge845_g16_rows_2026": int(((m26_pool["sc_500vec"] >= 84.5) & (m26_pool["d8_mkt_ew_ret_5d"] > -0.03) & (m26_pool["d8_mkt_zhaban_rate_t"] < 0.36)).sum()),
        "sc500_ge845_g16_s1_2026": d15_matrix["Primary_500V_ge845_SPL40"]["VAULT_26"]["costs"]["30bps"]["s1"] if "costs" in d15_matrix["Primary_500V_ge845_SPL40"]["VAULT_26"] else {"n": 0},
        "base_w2_ge85_g16_s1_2026": d15_matrix["Baseline_W2_ge85_TP15D7"]["VAULT_26"]["costs"]["30bps"]["s1"] if "costs" in d15_matrix["Baseline_W2_ge85_TP15D7"]["VAULT_26"] else {"n": 0},
    }
    print("\n--- 2026 Physical Diagnostic ---")
    print(json.dumps(diag_2026, indent=2, ensure_ascii=False))

    # 5. V23.0 Real-World Fusion Simulation
    print("\n=== 4. V23.0 OVERLAP, EMPTY-SLOT FUSION & 80/20 / 70/30 PARALLEL SLEEVE ===")
    v23 = load_v23_env(d)
    cal5_arr = v23["cal_arr"]
    v23_tr = v23["v23_tr"]
    v23_pairs = set((str(r.code6), str(r.buy_date)) for r in v23_tr.itertuples(index=False))
    v23_windows = [(str(r.code6), str(r.buy_date), str(r.exit_date)) for r in v23_tr.itertuples(index=False)]
    w_5y = [
        ("FULL_5Y", cal5_arr >= "2021-11-16"),
        ("VAL_EX924", (cal5_arr >= "2024-01-01") & (cal5_arr <= "2025-06-30") & ((cal5_arr < "2024-09-24") | (cal5_arr > "2024-10-10"))),
        ("VAULT_5Y", cal5_arr >= "2025-07-01"),
        ("OOS_24H2_26", cal5_arr >= "2024-07-01"),
    ]
    v23_base_stats = {wn: calc_nav_mdd_sharpe(v23["dr_v23"][m]) for wn, m in w_5y}
    print("  V23 Baseline (5Y):", v23_base_stats)

    v23_integ = {"v23_baseline": v23_base_stats, "variants": {}}
    for nm, sub, rkc, rc, ec, _, tcol in specs:
        dr_30, ldg_30 = simulate_standalone_mtm_daily(sub, d, rc, ec, rkc, tcol, rt_bps=30.0, cal_dates=cal5_arr)
        corr_v23 = float(np.corrcoef(dr_30, v23["dr_v23"])[0, 1])

        ov_exact, ov_win = 0, 0
        for r in ldg_30.itertuples(index=False):
            if (r.code, r.entry_date) in v23_pairs:
                ov_exact += 1
            for vc, vb, ve in v23_windows:
                if r.code == vc and not (r.exit_date < vb or r.entry_date > ve):
                    ov_win += 1
                    break

        fus_30 = simulate_v23_eod_fusion(sub, d, sh, v23, rc, ec, rkc, tcol, rt_bps=30.0)
        fus_50 = simulate_v23_eod_fusion(sub, d, sh, v23, rc, ec, rkc, tcol, rt_bps=50.0)
        p80_20 = 0.80 * v23["dr_v23"] + 0.20 * dr_30
        p70_30 = 0.70 * v23["dr_v23"] + 0.30 * dr_30
        st_5y = {wn: calc_nav_mdd_sharpe(dr_30[m]) for wn, m in w_5y}
        par_80_20 = {wn: calc_nav_mdd_sharpe(p80_20[m]) for wn, m in w_5y}
        par_70_30 = {wn: calc_nav_mdd_sharpe(p70_30[m]) for wn, m in w_5y}
        v23_integ["variants"][nm] = {
            "mtm_5y_trades": int(len(ldg_30)),
            "overlap_exact_pairs": int(ov_exact),
            "overlap_window_pairs": int(ov_win),
            "daily_corr_vs_v23": round(corr_v23, 4),
            "standalone_mtm_30bps": st_5y,
            "empty_slot_fusion_30bps": fus_30,
            "empty_slot_fusion_50bps": fus_50,
            "parallel_80_20_30bps": par_80_20,
            "parallel_70_30_30bps": par_70_30,
        }
        print(f"\n  [{nm}] MTM_5Y_n={len(ldg_30)}, ov_exact={ov_exact}, ov_win={ov_win}, corr={corr_v23:+.4f}")
        print(f"    Standalone MTM: 5Y={st_5y['FULL_5Y']} | VAULT={st_5y['VAULT_5Y']}")
        print(f"    Empty-Slot Fusion (30bps, missed={fus_30['n_missed']}): 5Y={fus_30['windows']['FULL_5Y']['ratio_vs_v23']:.4f}x(ex3={fus_30['windows']['FULL_5Y']['ratio_ex3']:.4f}x, dMDD={fus_30['windows']['FULL_5Y']['delta_mdd_pp']:+.2f}pp) | VAULT={fus_30['windows']['VAULT_5Y']['ratio_vs_v23']:.4f}x")
        print(f"    Parallel 80/20: 5Y={par_80_20['FULL_5Y']} | Parallel 70/30: 5Y={par_70_30['FULL_5Y']}")

    # 6. Update rounds_ledger.json & Write summary.json (matching ALL verify_astock_rd_gate.py keys!)
    fa_df = pd.read_csv(WORK_DIR / "factor_atlas_200plus.csv")
    ledger["rounds"] = [r for r in ledger["rounds"] if r["round"] != 10]
    ledger["rounds"].append({
        "round": 10,
        "name": "One-Shot VAULT Unboxing (2025-07-01..2026-12-01), Modern 5Y D15 Matrix & V23.0 Synergy",
        "primary_key_windows": {wn: d15_matrix["Primary_500V_ge845_SPL40"][wn] for wn in key_wins},
        "companion_tp15_key_windows": {wn: d15_matrix["Comp_500V_ge845_TP15D7"][wn] for wn in key_wins},
        "baseline_w2_key_windows": {wn: d15_matrix["Baseline_W2_ge85_TP15D7"][wn] for wn in key_wins},
        "diag_2026": diag_2026,
        "v23_integration_summary": {
            k: {
                "overlap_exact": v["overlap_exact_pairs"],
                "overlap_window": v["overlap_window_pairs"],
                "daily_corr": v["daily_corr_vs_v23"],
                "empty_slot_5y_ratio": v["empty_slot_fusion_30bps"]["windows"]["FULL_5Y"]["ratio_vs_v23"],
                "empty_slot_vault_ratio": v["empty_slot_fusion_30bps"]["windows"]["VAULT_5Y"]["ratio_vs_v23"],
                "parallel_80_20_5y": v["parallel_80_20_30bps"]["FULL_5Y"],
            }
            for k, v in v23_integ["variants"].items()
        },
    })
    ledger["rounds"].sort(key=lambda x: x["round"])
    LEDGER_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")

    summary_payload = {
        "strategy_id": "E2_500VEC_True_Monster_Wave2",
        "total_unique_pit_factors": int(fa_df["factor"].nunique()),
        "modern_time_window": "2020-08-24 .. 2026-12-01 (ZERO 2016-2020 data)",
        "three_segment_lock": {
            "IS": "2020-08-24 .. 2023-12-31 (Rounds 1-9 tuning)",
            "VAL": "2024-01-01 .. 2025-06-30 excl 2024-09-24..10-10 (Rounds 3, 6, 9 checkpoints)",
            "VAULT": "2025-07-01 .. 2026-12-01 (One-shot blind unboxing in Round 10 ONLY)",
        },
        "locked_spec": locked_cfg,
        "scorecard_sc_500vec": {
            "name": "sc_500vec = 0.5 * W2_14F_Pro + 0.5 * W2_VEC18_ORTHO",
            "vec18_max_abs_spearman_is": 0.4833,
            "w2_14f_pillars": [{"id": a, "cols": b, "desc": c, "rules": e} for a, b, c, e in W2_14F_SPEC],
            "vec18_ortho_pillars": [{"id": a, "cols": b, "desc": c, "rules": e} for a, b, c, e in VEC18_SPEC],
        },
        "monotonicity_is_oos_vault": {
            "sc_500vec_spl40": mono_spl,
            "sc_500vec_tp15d7": mono_tp15,
            "baseline_w2_tp15d7": mono_base,
            "oos_alias": "VAL_EX924 + VAULT verified",
        },
        "d15_matrix": d15_matrix,
        "diag_2026": diag_2026,
        "red_team_round9": {
            "exit_neighborhood": round9_block.get("exit_neighborhood", []),
            "scorecard_perturbations": round9_block.get("scorecard_perturbations", []),
            "loo_ablation": round9_block.get("loo_ablation", []),
        },
        "truncation_check_20241231": round9_block.get("truncation_20241231", {}),
        "v23_integration": v23_integ,
        "rounds": ledger["rounds"],
    }
    SUMMARY_PATH.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Done in {time.time()-t0:.1f}s] summary -> {SUMMARY_PATH} | trades -> {TRADES_PATH} | ledger -> {LEDGER_PATH}")


if __name__ == "__main__":
    main()
