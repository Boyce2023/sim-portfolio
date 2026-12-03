#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
redteam_v23.py — Red-team 4 tortures:
1) 11-year annual breakdown (2016..2026)
2) +-20% parameter neighborhood perturbation
3) ex3 (top 3 trades removed) & ex924 ablation
4) Exact V23.0 T+1 09:25 empty-slot integration (0/282 crowding check)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from exit_lib import get_calendars, select_pool_candidates
from exit_trees import simulate_exit_single, eval_event_series, _try_tp

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
V23_CACHE = SIM / "backtests_astock2/v32_short_term_seamless_adapter_20261202/cache_v23_baseline"
TRD_DAYS_YEAR = 242.0


def calc_top2_dd(dr: np.ndarray) -> tuple[float, float]:
    if len(dr) == 0:
        return 0.0, 0.0
    cv = np.cumprod(1.0 + dr)
    pk = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
    dd = (pk - cv) / pk
    eps, i = [], 0
    while i < len(dd):
        if dd[i] > 1e-12:
            j = i
            while j < len(dd) and dd[j] > 1e-12:
                j += 1
            eps.append(float(np.max(dd[i:j]) * 100.0))
            i = j
        else:
            i += 1
    eps.sort(reverse=True)
    return (round(eps[0], 2) if eps else 0.0), (round(eps[1], 2) if len(eps) > 1 else 0.0)


def run_yearly_breakdown(ev_df: pd.DataFrame, d: dict[str, Any], rt_bps: float = 50.0) -> list[dict[str, Any]]:
    dates = d["dates"]
    csi = d["csi300_c"]
    fee = rt_bps / 10000.0
    rows = []
    for yr in range(2016, 2027):
        lo, hi = f"{yr}-01-01", f"{yr}-12-31"
        m_d = (dates >= lo) & (dates <= hi)
        idxs = np.flatnonzero(m_d)
        csi_ret = (float(csi[idxs[-1]] / csi[max(0, idxs[0] - 1)]) - 1.0) * 100.0 if len(idxs) else 0.0
        sub = ev_df[(ev_df["ds_t"] >= lo) & (ev_df["ds_t"] <= hi)].sort_values("t1")
        if sub.empty:
            rows.append({"year": yr, "n_ev": 0, "n_stk": 0, "wr_pct": None, "mean_net_pct": None, "ew_ret_pct": 0.0, "csi300_pct": round(csi_ret, 2), "excess_pp": round(-csi_ret, 2)})
            continue
        nr = (1.0 + sub["gross_ret"].to_numpy(float)) * (1.0 - fee) - 1.0
        ew_ret_pct = (float(np.prod(1.0 + nr)) - 1.0) * 100.0
        rows.append({
            "year": yr,
            "n_ev": int(len(sub)),
            "n_stk": int(sub["n_stk"].sum()),
            "wr_pct": round(float((nr > 0).mean() * 100.0), 1),
            "mean_gross_pct": round(float(sub["gross_ret"].mean() * 100.0), 2),
            "mean_net_pct": round(float(nr.mean() * 100.0), 2),
            "ew_ret_pct": round(ew_ret_pct, 2),
            "csi300_pct": round(csi_ret, 2),
            "excess_pp": round(ew_ret_pct - csi_ret, 2),
        })
    return rows


def collect_events(
    d: dict[str, Any],
    m_base: dict[str, Any],
    evs: list[tuple[int, int]],
    pool: str,
    sel_mode: str,
    exit_mode: str,
    **pool_kw: Any,
) -> pd.DataFrame:
    rows = []
    dates = d["dates"]
    for _, ti in evs:
        js = select_pool_candidates(d, m_base, ti, pool, sel_mode, **pool_kw)
        if len(js) == 0:
            continue
        legs = []
        for j in js:
            res = simulate_exit_single(d, m_base, ti, int(j), exit_mode)
            if res is not None:
                legs.append(res)
        if not legs:
            continue
        rows.append({
            "ti": int(ti),
            "t1": int(ti + 1),
            "ds_t": str(dates[ti]),
            "ds_t1": str(dates[ti + 1]),
            "n_stk": int(len(legs)),
            "ex_ti_max": max(x["ex_ti"] for x in legs),
            "hold_days": float(np.mean([x["hold_days"] for x in legs])),
            "gross_ret": float(np.mean([x["gross_ret"] for x in legs])),
            "js": [x["j"] for x in legs],
        })
    return pd.DataFrame(rows)


def run_neighborhood_perturbation(d: dict[str, Any], m_base: dict[str, Any], cal_name: str, pool: str, sel_mode: str, exit_mode: str, rt_bps: float = 50.0) -> list[dict[str, Any]]:
    is_s = (cal_name == "Cal_Strict")
    specs = [
        ("BASELINE", {}),
        ("Burst_-20pct", {"b_ew": 0.016 if is_s else 0.0112, "b_up": 0.64 if is_s else 0.58, "b_zt": 56 if is_s else 36}),
        ("Burst_+20pct", {"b_ew": 0.024 if is_s else 0.0168, "b_up": 0.90 if is_s else 0.86, "b_zt": 84 if is_s else 54}),
        ("DivUp_-20pct(0.34)", {"div_up": 0.336}),
        ("DivUp_+20pct(0.50)", {"div_up": 0.504}),
        ("Pullback_-20pct[-7.2,-0.8]", {"r1_lo": -0.072, "r1_hi": -0.008}),
        ("Pullback_+20pct[-10.8,-1.2]", {"r1_lo": -0.108, "r1_hi": -0.012}),
        ("LowOpen_-20pct[-5.6,-1.2]", {"gap_lo": -0.056, "gap_hi": -0.012}),
        ("LowOpen_+20pct[-8.4,-1.8]", {"gap_lo": -0.084, "gap_hi": -0.018}),
        ("LowOpen_Wide[-8,-1]", {"gap_lo": -0.08, "gap_hi": -0.01}),
        ("PoolB_r3_-20pct(4%)", {"b_r3_lo": 0.04}),
        ("PoolB_r3_+20pct(6%)", {"b_r3_lo": 0.06}),
    ]
    out = []
    for nm, p in specs:
        ck = {"b_ew_s" if is_s else "b_ew_w": p["b_ew"]} if "b_ew" in p else {}
        if "b_up" in p:
            ck["b_up_s" if is_s else "b_up_w"] = p["b_up"]
        if "b_zt" in p:
            ck["b_zt_s" if is_s else "b_zt_w"] = p["b_zt"]
        if "div_up" in p:
            ck["div_up"] = p["div_up"]
        evs = get_calendars(d, **ck)[cal_name]
        pk = {k: v for k, v in p.items() if k in ("r1_lo", "r1_hi", "gap_lo", "gap_hi", "b_r3_lo")}
        df_ev = collect_events(d, m_base, evs, pool, sel_mode, exit_mode, **pk)
        st = eval_event_series(df_ev, d, rt_bps=rt_bps, ex3=False, ex924=False)
        st_ex924 = eval_event_series(df_ev, d, rt_bps=rt_bps, ex3=False, ex924=True)
        out.append({
            "perturbation": nm,
            "FULL_10Y": st.get("FULL_10Y", {}),
            "IS_21_23": st.get("IS_21_23", {}),
            "OOS_FULL": st.get("OOS_FULL", {}),
            "OOS_ex924": st_ex924.get("OOS_FULL", {}),
        })
    return out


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
        "cal5": cal5, "cal_arr": np.array(cal5, dtype="<U10"), "T5": T5, "d2i5": d2i5,
        "nf_map": np.array([d["d2i"][dt] for dt in cal5], dtype=np.int32),
        "st_by_buy": st_by_buy, "st_busy": st_busy, "intra_arr": intra_arr, "waits_arr": waits_arr,
        "dr_v23": dr_v23,
        "csi300_ret": bench["csi300_cc_ret"].fillna(0.0).to_numpy(float),
        "csi1000_ret": bench["csi1000_cc_ret"].fillna(0.0).to_numpy(float),
    }


def simulate_v23_with_exit_tree(
    d: dict[str, Any],
    m_base: dict[str, Any],
    v23: dict[str, Any],
    picks_by_t5: dict[int, list[int]],
    exit_mode: str = "E2_T2_Close",
    rt_bps: float = 50.0,
    preempt_mode: str = "EXACT_TRIGGER",
    entry_mode: str = "C_STRICT",
    preempt_extra_bps: float = 20.0,
) -> dict[str, Any]:
    T5 = v23["T5"]
    nf_map = v23["nf_map"]
    cal5 = v23["cal5"]
    cal_arr = v23["cal_arr"]
    st_by_buy = v23["st_by_buy"]
    ao, ah, ac = d["adj_open"], d["adj_high"], d["adj_close"]
    ht, is_zt, is_dt = d["has_trade"], d["is_zt"], d["is_dt"]
    so, sc = m_base["sellable_open"], m_base["sellable_close"]

    if entry_mode == "C_STRICT":
        elig = (~v23["st_busy"]) & (~v23["intra_arr"]) & (~v23["waits_arr"])
    elif entry_mode == "C_WIDE":
        elig = (~v23["st_busy"]) & (~v23["intra_arr"])
    else:
        elig = ~v23["st_busy"]

    c_buy = max(0.0, rt_bps / 20000.0 - 0.00025)
    c_sell = rt_bps / 20000.0 + 0.00025
    c_pre_ex = preempt_extra_bps / 10000.0

    cash, st_pos, st_eq, ad_pos = 1.0, None, 0.0, None
    daily_ret = np.zeros(T5, dtype=float)
    st_taken, st_missed, n_locks, ad_trades = 0, [], 0, []

    for t in range(T5):
        if st_pos is not None:
            prev_eq = st_eq
        elif ad_pos is not None:
            prev_eq = ad_pos["settled_cash"] + sum(lg["sh"] * lg["last_px"] for lg in ad_pos["legs"])
        else:
            prev_eq = cash

        st_exited_today = False
        ad_exited_at_open = False

        # 1) Step overnight V23 position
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

        # 2) Preempt or scheduled open exits for active overnight ad_pos
        if ad_pos is not None and t > ad_pos["ent_t"]:
            want_pre = (tr_today is not None) if preempt_mode == "EXACT_TRIGGER" else (
                (tr_today is not None) or v23["intra_arr"][t] or v23["waits_arr"][t]
            )
            if preempt_mode == "ZERO_CONFLICT":
                want_pre = False
            if want_pre:
                can_all = all(bool(so[nf_t, lg["j"]]) for lg in ad_pos["legs"])
                if can_all:
                    proc = ad_pos["settled_cash"] + sum(lg["sh"] * float(ao[nf_t, lg["j"]]) * (1.0 - c_sell - c_pre_ex) for lg in ad_pos["legs"])
                    ad_trades.append({
                        "entry_date": cal5[ad_pos["ent_t"]], "exit_date": cal5[t],
                        "hold_days": int(t - ad_pos["ent_t"]), "ret": float(proc / ad_pos["cb"] - 1.0),
                        "reason": f"PREEMPT_{tr_today['strategy'] if tr_today else 'STRICT'}", "preempted": True,
                    })
                    cash, ad_pos, ad_exited_at_open = proc, None, True
                else:
                    n_locks += 1
                    ad_pos["pending_pre"] = True
            elif exit_mode == "E1_T2_Open" or ad_pos.get("pending_open"):
                rem, add_c = [], 0.0
                for lg in ad_pos["legs"]:
                    jj = lg["j"]
                    if so[nf_t, jj]:
                        add_c += lg["sh"] * float(ao[nf_t, jj]) * (1.0 - c_sell)
                    else:
                        rem.append(lg)
                ad_pos["settled_cash"] += add_c
                ad_pos["legs"] = rem
                if not rem:
                    ad_trades.append({
                        "entry_date": cal5[ad_pos["ent_t"]], "exit_date": cal5[t],
                        "hold_days": int(t - ad_pos["ent_t"]), "ret": float(ad_pos["settled_cash"] / ad_pos["cb"] - 1.0),
                        "reason": "E1_OPEN", "preempted": False,
                    })
                    cash, ad_pos, ad_exited_at_open = ad_pos["settled_cash"], None, True
                else:
                    ad_pos["pending_open"] = True

        # 3a) V23 09:25 buy
        st_handled = False
        if tr_today is not None and tr_today["buy_hhmm"] <= 930.0:
            st_handled = True
            if ad_pos is None:
                st_eq = cash * tr_today["seg_map"].get(t, 1.0)
                cash = 0.0
                if t == tr_today["ei"]:
                    st_taken += 1
                    cash, st_eq, st_exited_today = st_eq, 0.0, True
                else:
                    st_pos = tr_today
            else:
                st_missed.append({"date": cal5[t], "strategy": tr_today["strategy"], "code6": tr_today["code6"]})

        # 3b) Adapter 09:25 entry
        if (ad_pos is None and st_pos is None and (not st_exited_today) and (not ad_exited_at_open)
                and (not st_handled) and elig[t] and t < T5 - 1):
            js = picks_by_t5.get(t, [])
            ok_next = True
            if preempt_mode == "ZERO_CONFLICT":
                for off in range(1, 6):
                    if t + off < T5 and (st_by_buy.get(t + off) or v23["intra_arr"][t + off] or v23["waits_arr"][t + off]):
                        ok_next = False
                        break
            if js and ok_next:
                alloc = cash / len(js)
                legs = []
                for jj in js:
                    p_in = float(ao[nf_t, jj])
                    if np.isfinite(p_in) and p_in > 0:
                        # Precompute deterministic target exit via simulate_exit_single on 10Y index
                        ti_10y = nf_t - 1
                        sim_leg = simulate_exit_single(d, m_base, ti_10y, int(jj), exit_mode)
                        if sim_leg is not None:
                            ex_ds = str(d["dates"][sim_leg["ex_ti"]])
                            ex_t5 = v23["d2i5"].get(ex_ds, T5 - 1)
                            tgt_px_raw = p_in * (1.0 + sim_leg["gross_ret"])
                        else:
                            ex_t5 = min(t + 1, T5 - 1)
                            tgt_px_raw = float(ac[nf_t, jj])
                        sh = (alloc / (1.0 + c_buy)) / p_in
                        legs.append({
                            "j": int(jj), "sh": sh, "p_in": p_in, "last_px": p_in,
                            "tgt_ex_t5": int(min(ex_t5, T5 - 1)), "tgt_px": float(tgt_px_raw),
                            "reason": sim_leg["reason"] if sim_leg else exit_mode,
                        })
                if len(legs) == len(js):
                    ad_pos = {"ent_t": t, "cb": cash, "settled_cash": 0.0, "legs": legs}
                    cash = 0.0

        # 3c) V23 intraday buy
        if tr_today is not None and not st_handled:
            if ad_pos is None:
                st_eq = cash * tr_today["seg_map"].get(t, 1.0)
                cash = 0.0
                if t == tr_today["ei"]:
                    st_taken += 1
                    cash, st_eq, st_exited_today = st_eq, 0.0, True
                else:
                    st_pos = tr_today
            else:
                st_missed.append({"date": cal5[t], "strategy": tr_today["strategy"], "code6": tr_today["code6"]})

        # 4) EOD MTM & scheduled leg exits (for t > ent_t)
        if st_pos is not None:
            end_eq = st_eq
        elif ad_pos is not None:
            rem, add_c = [], 0.0
            for lg in ad_pos["legs"]:
                jj = lg["j"]
                cur_ac = float(ac[nf_t, jj]) if (ht[nf_t, jj] and np.isfinite(ac[nf_t, jj]) and ac[nf_t, jj] > 0) else lg["last_px"]
                if t > ad_pos["ent_t"] and (t >= lg["tgt_ex_t5"] or ad_pos.get("pending_pre")):
                    # If target reached and sellable (for intra_tp / gap_tp, exact tgt_px; else sellable_close)
                    if "tp" in lg["reason"] and t == lg["tgt_ex_t5"]:
                        add_c += lg["sh"] * lg["tgt_px"] * (1.0 - c_sell)
                        continue
                    elif sc[nf_t, jj]:
                        add_c += lg["sh"] * cur_ac * (1.0 - c_sell)
                        continue
                lg["last_px"] = cur_ac
                rem.append(lg)
            ad_pos["settled_cash"] += add_c
            ad_pos["legs"] = rem
            if not rem:
                ad_trades.append({
                    "entry_date": cal5[ad_pos["ent_t"]], "exit_date": cal5[t],
                    "hold_days": int(t - ad_pos["ent_t"]), "ret": float(ad_pos["settled_cash"] / ad_pos["cb"] - 1.0),
                    "reason": exit_mode, "preempted": False,
                })
                cash, ad_pos = ad_pos["settled_cash"], None
                end_eq = cash
            else:
                end_eq = ad_pos["settled_cash"] + sum(lg["sh"] * lg["last_px"] for lg in ad_pos["legs"])
        else:
            end_eq = cash

        daily_ret[t] = end_eq / max(prev_eq, 1e-12) - 1.0

    if ad_pos is not None:
        proc = ad_pos["settled_cash"] + sum(lg["sh"] * lg["last_px"] * (1.0 - c_sell) for lg in ad_pos["legs"])
        ad_trades.append({
            "entry_date": cal5[ad_pos["ent_t"]], "exit_date": cal5[T5 - 1],
            "hold_days": int((T5 - 1) - ad_pos["ent_t"]), "ret": float(proc / ad_pos["cb"] - 1.0),
            "reason": "EOD_HORIZON", "preempted": False,
        })

    # Eval D15 windows
    dr_b = v23["dr_v23"]
    c300 = v23["csi300_ret"]
    tdf = pd.DataFrame(ad_trades)
    wins = [
        ("FULL_5Y", cal_arr >= "2021-11-16"),
        ("IS_21_24H1", (cal_arr >= "2021-11-16") & (cal_arr <= "2024-06-30")),
        ("OOS_24H2_26", cal_arr >= "2024-07-01"),
        ("OOS_ex924", (cal_arr >= "2024-07-01") & ((cal_arr < "2024-09-24") | (cal_arr > "2024-11-15"))),
        ("OOS_25_26", cal_arr >= "2025-01-01"),
    ]
    w_out = {}
    for wn, m in wins:
        ds, db = daily_ret[m], dr_b[m]
        nav, bnav = float(np.prod(1.0 + ds)), float(np.prod(1.0 + db))
        mdd, _ = calc_top2_dd(ds)
        bmdd, _ = calc_top2_dd(db)
        c3 = (float(np.prod(1.0 + c300[m])) - 1.0) * 100.0
        sub_t = tdf[(tdf["entry_date"] >= cal_arr[m][0]) & (tdf["entry_date"] <= cal_arr[m][-1])] if not tdf.empty else tdf
        n_ad = int(len(sub_t))
        if n_ad > 0:
            ra = np.sort(sub_t["ret"].to_numpy(float))
            top3 = float(np.prod(1.0 + np.maximum(ra[-min(3, n_ad):], 0.0)))
            ratio_ex3 = (nav / bnav) / max(top3, 1e-12)
            ad_wr = round(float((ra > 0).mean() * 100.0), 1)
            ad_mean = round(float(ra.mean() * 100.0), 2)
        else:
            ratio_ex3, ad_wr, ad_mean = nav / bnav, 0.0, 0.0
        w_out[wn] = {
            "nav": round(nav, 4), "base_nav": round(bnav, 4),
            "ratio_vs_base": round(nav / bnav, 4),
            "ratio_ex3": round(ratio_ex3, 4),
            "mdd_pct": mdd, "delta_mdd_pp": round(mdd - bmdd, 2),
            "excess_csi300_pp": round((nav - 1.0) * 100.0 - c3, 1),
            "n_ad": n_ad, "ad_wr_pct": ad_wr, "ad_mean_pct": ad_mean,
        }

    pre_sub = tdf[tdf["preempted"]] if not tdf.empty else tdf
    nat_sub = tdf[~tdf["preempted"]] if not tdf.empty else tdf
    return {
        "st_taken": int(st_taken),
        "n_missed_short": int(len(st_missed)),
        "n_locks": int(n_locks),
        "preempted_n": int(len(pre_sub)),
        "preempted_mean_pct": round(float(pre_sub["ret"].mean() * 100.0), 2) if len(pre_sub) else None,
        "natural_n": int(len(nat_sub)),
        "natural_mean_pct": round(float(nat_sub["ret"].mean() * 100.0), 2) if len(nat_sub) else None,
        "windows": w_out,
        "trades": ad_trades,
    }
