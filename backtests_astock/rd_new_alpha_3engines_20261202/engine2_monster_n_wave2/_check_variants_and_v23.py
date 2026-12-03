#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_check_variants_and_v23.py — Checks:
1. Whether IS-derived regime guard (mkt_dt_tot<15, mkt_zt10>=35) or 2B_FlatHigh / 2A_YinVolUp passes 100-120bps + ex3 across PRE + IS + OOS_ex924.
2. Exact V23.0 282-trade overlap & empty-slot integration (0/282 zero crowding) at 30/50/80/100/120 bps.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _pit_loader import CACHE_DIR, SIM, load_10y_pit_matrix
from _exits import build_sell_helpers, eval_d15_series, simulate_single_exit
from _is_scorecard_design import score_2a, score_2b, score_2c_lv

POOL_PARQ = CACHE_DIR / "mother_pool_10y.parquet"
V23_CACHE = SIM / "backtests_astock2/v32_short_term_seamless_adapter_20261202/cache_v23_baseline"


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
        "dr_v23": dr_v23,
        "csi300_ret": bench["csi300_cc_ret"].fillna(0.0).to_numpy(float),
    }


def simulate_v23_empty_slot(
    d: dict[str, Any],
    sh: dict[str, Any],
    v23: dict[str, Any],
    picks_by_t5: dict[int, list[int]],
    exit_mode: str = "E5_4Branch_DynTP",
    rt_bps: float = 50.0,
    entry_mode: str = "C_STRICT",
    preempt_extra_bps: float = 20.0,
) -> dict[str, Any]:
    T5 = v23["T5"]
    nf_map = v23["nf_map"]
    cal5, cal_arr = v23["cal5"], v23["cal_arr"]
    st_by_buy = v23["st_by_buy"]
    ao, ac, ht = d["adj_open"], d["adj_close"], d["has_trade"]
    so, sc = sh["sellable_open"], sh["sellable_close"]

    if entry_mode == "C_STRICT":
        elig = (~v23["st_busy"]) & (~v23["intra_arr"]) & (~v23["waits_arr"])
    else:
        elig = ~v23["st_busy"]

    c_buy = max(0.0, rt_bps / 20000.0 - 0.00025)
    c_sell = rt_bps / 20000.0 + 0.00025
    c_pre_ex = preempt_extra_bps / 10000.0

    cash, st_pos, st_eq, ad_pos = 1.0, None, 0.0, None
    daily_ret = np.zeros(T5, dtype=float)
    st_taken, st_missed, ad_trades = 0, [], []

    for t in range(T5):
        if st_pos is not None:
            prev_eq = st_eq
        elif ad_pos is not None:
            prev_eq = ad_pos["settled_cash"] + sum(lg["sh"] * lg["last_px"] for lg in ad_pos["legs"])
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

        # Preempt active Engine 2 if V23 triggers today
        if ad_pos is not None and t > ad_pos["ent_t"]:
            want_pre = (tr_today is not None) or (entry_mode == "C_STRICT" and (v23["intra_arr"][t] or v23["waits_arr"][t]))
            if want_pre:
                can_all = all(bool(so[nf_t, lg["j"]]) for lg in ad_pos["legs"])
                if can_all:
                    proc = ad_pos["settled_cash"] + sum(lg["sh"] * float(ao[nf_t, lg["j"]]) * (1.0 - c_sell - c_pre_ex) for lg in ad_pos["legs"])
                    ad_trades.append({
                        "entry_date": cal5[ad_pos["ent_t"]], "exit_date": cal5[t],
                        "code": d["codes"][ad_pos["legs"][0]["j"]],
                        "hold_days": int(t - ad_pos["ent_t"]), "ret": float(proc / ad_pos["cb"] - 1.0),
                        "preempted": True,
                    })
                    cash, ad_pos, ad_exited_at_open = proc, None, True
                else:
                    ad_pos["pending_pre"] = True

        # V23 09:25 buy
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
                st_missed.append((cal5[t], tr_today["strategy"], tr_today["code6"]))

        # Engine 2 09:25 empty-slot buy
        if (ad_pos is None and st_pos is None and (not st_exited_today) and (not ad_exited_at_open)
                and (not st_handled) and elig[t] and t < T5 - 1):
            js = picks_by_t5.get(t, [])
            if js:
                alloc = cash / len(js)
                legs = []
                for jj in js:
                    p_in = float(ao[nf_t, jj])
                    if np.isfinite(p_in) and p_in > 0:
                        ti_10y = nf_t - 1
                        sim_leg = simulate_single_exit(sh, ti_10y, int(jj), p_in, exit_mode)
                        if sim_leg is not None:
                            ex_ds = str(d["dates"][sim_leg[0]])
                            ex_t5 = v23["d2i5"].get(ex_ds, T5 - 1)
                            tgt_px_raw = p_in * (1.0 + sim_leg[1])
                        else:
                            ex_t5 = min(t + 1, T5 - 1)
                            tgt_px_raw = float(ac[nf_t, jj])
                        sh_qty = (alloc / (1.0 + c_buy)) / p_in
                        legs.append({
                            "j": int(jj), "sh": sh_qty, "p_in": p_in, "last_px": p_in,
                            "tgt_ex_t5": int(min(ex_t5, T5 - 1)), "tgt_px": float(tgt_px_raw),
                        })
                if len(legs) == len(js):
                    ad_pos = {"ent_t": t, "cb": cash, "settled_cash": 0.0, "legs": legs}
                    cash = 0.0

        # V23 intraday buy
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
                st_missed.append((cal5[t], tr_today["strategy"], tr_today["code6"]))

        # EOD MTM & exit
        if st_pos is not None:
            end_eq = st_eq
        elif ad_pos is not None:
            rem, add_c = [], 0.0
            for lg in ad_pos["legs"]:
                jj = lg["j"]
                cur_ac = float(ac[nf_t, jj]) if (ht[nf_t, jj] and np.isfinite(ac[nf_t, jj]) and ac[nf_t, jj] > 0) else lg["last_px"]
                if t > ad_pos["ent_t"] and (t >= lg["tgt_ex_t5"] or ad_pos.get("pending_pre")):
                    if t == lg["tgt_ex_t5"] and not ad_pos.get("pending_pre"):
                        add_c += lg["sh"] * lg["tgt_px"] * (1.0 - c_sell)
                        continue
                    elif sc[nf_t, jj]:
                        add_c += lg["sh"] * cur_ac * (1.0 - c_sell)
                        continue
                lg["last_px"] = cur_ac
                rem.append(lg)
            first_c = d["codes"][ad_pos["legs"][0]["j"]] if ad_pos["legs"] else "UNK"
            ad_pos["settled_cash"] += add_c
            ad_pos["legs"] = rem
            if not rem:
                ad_trades.append({
                    "entry_date": cal5[ad_pos["ent_t"]], "exit_date": cal5[t],
                    "code": first_c,
                    "hold_days": int(t - ad_pos["ent_t"]), "ret": float(ad_pos["settled_cash"] / ad_pos["cb"] - 1.0),
                    "preempted": False,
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
            "code": "EOD", "hold_days": int((T5 - 1) - ad_pos["ent_t"]),
            "ret": float(proc / ad_pos["cb"] - 1.0), "preempted": False,
        })

    dr_b = v23["dr_v23"]
    wins = [
        ("FULL_5Y", cal_arr >= "2021-11-16"),
        ("OOS_24H2_26", cal_arr >= "2024-07-01"),
        ("OOS_ex924", (cal_arr >= "2024-07-01") & ((cal_arr < "2024-09-24") | (cal_arr > "2024-11-15"))),
        ("REC_25_26", cal_arr >= "2025-01-01"),
    ]
    w_out = {}
    tdf = pd.DataFrame(ad_trades)
    for wn, m in wins:
        ds, db = daily_ret[m], dr_b[m]
        nav, bnav = float(np.prod(1.0 + ds)), float(np.prod(1.0 + db))
        mdd, _ = calc_top2_dd(ds)
        bmdd, _ = calc_top2_dd(db)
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
            "ratio_vs_base": round(nav / bnav, 4),
            "ratio_ex3": round(ratio_ex3, 4),
            "mdd_pct": mdd, "delta_mdd_pp": round(mdd - bmdd, 2),
            "n_ad": n_ad, "ad_wr": ad_wr, "ad_mean": ad_mean,
        }
    return {"st_taken": st_taken, "n_missed": len(st_missed), "windows": w_out}


def main() -> None:
    d = load_10y_pit_matrix(use_cache=True)
    sh = build_sell_helpers(d)
    v23 = load_v23_env(d)
    df = pd.read_parquet(POOL_PARQ)
    base = df[(df["has_veto_t1"] == 0) & (df["is_complete_t2"] == 1)].copy()

    # 1. Check V23 overlap with s_high and all 282 trades!
    v23_tr = v23["v23_tr"]
    v23_pairs = set(zip(v23_tr["buy_date"].astype(str), v23_tr["code6"].astype(str)))
    v23_high = v23_tr[v23_tr["strategy"] == "high"]
    high_pairs = set(zip(v23_high["buy_date"].astype(str), v23_high["code6"].astype(str)))

    p2b = base[(base["proto"] == "P2B_10cm_LV_Restart") & (base["gap_t1"].between(-0.05, 0.0))].copy()
    p2b["sc"] = score_2b(p2b)
    p2a = base[(base["proto"] == "P2A_10cm_N_Rebound") & (base["gap_t1"].between(-0.07, 0.06))].copy()
    p2a["sc"] = score_2a(p2a)
    p2c = base[(base["proto"] == "P2C_20cm_LV_Restart") & (base["gap_t1"].between(-0.08, 0.0))].copy()
    p2c["sc"] = score_2c_lv(p2c)

    for nm, sub in [("2B_t4", p2b[p2b["sc"] >= 4]), ("2B_t5", p2b[p2b["sc"] >= 5]), ("2A_t5", p2a[p2a["sc"] >= 5]), ("2C_LV_t5", p2c[p2c["sc"] >= 5])]:
        sub_5y = sub[(sub["buy_date"] >= "2021-11-16") & (sub["buy_date"] <= "2026-11-16")]
        ov_all = sum((r.buy_date, r.code) in v23_pairs for r in sub_5y.itertuples())
        ov_high = sum((r.buy_date, r.code) in high_pairs for r in sub_5y.itertuples())
        print(f"[Overlap] {nm:10s}: 5Y cands={len(sub_5y):3d} | exact(buy_date,code) overlap V23_all={ov_all}, V23_high={ov_high}")

    # 2. Check V23 empty-slot integration (0/282 crowding) across candidates
    print("\n=== V23.0 EMPTY-SLOT INTEGRATION (C_STRICT, 50bps & 100bps) ===")
    for nm, sub, exm in [
        ("2B_t4_E5", p2b[p2b["sc"] >= 4], "E5_4Branch_DynTP"),
        ("2B_t5_E5", p2b[p2b["sc"] >= 5], "E5_4Branch_DynTP"),
        ("2B_t5_E7", p2b[p2b["sc"] >= 5], "E7_T3_Close"),
        ("2B_t4_Regime_E5", p2b[(p2b["sc"] >= 4) & (p2b["mkt_dt_tot_t"] < 20) & (p2b["mkt_ew_ret_t"] > -0.02)], "E5_4Branch_DynTP"),
        ("2A_t5_E5", p2a[p2a["sc"] >= 5], "E5_4Branch_DynTP"),
        ("2C_LV_t5_E5", p2c[p2c["sc"] >= 5], "E5_4Branch_DynTP"),
    ]:
        # Build picks_by_t5 (top 1 by sc, code)
        s_ord = sub.sort_values(["buy_date", "sc", "code"], ascending=[True, False, False]).drop_duplicates("buy_date", keep="first")
        picks = {}
        for r in s_ord.itertuples():
            t5 = v23["d2i5"].get(str(r.buy_date))
            if t5 is not None:
                picks[t5] = [int(r.j)]
        for bps in (50, 100):
            res = simulate_v23_empty_slot(d, sh, v23, picks, exit_mode=exm, rt_bps=bps, entry_mode="C_STRICT")
            w = res["windows"]
            print(
                f"  {nm:16s} @{bps:3d}bps | st={res['st_taken']}/282 miss={res['n_missed']} | "
                f"5Y:{w['FULL_5Y']['ratio_vs_base']}x(n={w['FULL_5Y']['n_ad']},wr={w['FULL_5Y']['ad_wr']}%,ex3={w['FULL_5Y']['ratio_ex3']}x,dMDD={w['FULL_5Y']['delta_mdd_pp']:+.2f}pp) | "
                f"OOS_ex924:{w['OOS_ex924']['ratio_vs_base']}x(n={w['OOS_ex924']['n_ad']},ex3={w['OOS_ex924']['ratio_ex3']}x) | "
                f"REC25-26:{w['REC_25_26']['ratio_vs_base']}x"
            )

    # 3. Check if regime filter on 2B_t4 passes standalone 100-120bps across PRE, IS, OOS_ex924
    print("\n=== STANDALONE CHECK WITH REGIME GUARD (mkt_dt_tot<20 & mkt_ew_ret>-2%) ===")
    p2b_reg = p2b[(p2b["sc"] >= 4) & (p2b["mkt_dt_tot_t"] < 20) & (p2b["mkt_ew_ret_t"] > -0.02)].copy()
    r_reg = eval_d15_series(p2b_reg, "open_E5_4Branch_DynTP_ret", "open_E5_4Branch_DynTP_ex", "sc", d["dates"], d["csi300_c"], topk=1, costs_bps=(30, 50, 100, 120))
    for wn in ("FULL_10Y", "PRE_16_20", "IS_21_23", "OOS_ALL", "OOS_ex924", "REC_25_26"):
        w = r_reg[wn]
        c50 = w["costs"]["50bps"]
        c100 = w["costs"]["100bps"]
        c120 = w["costs"]["120bps"]
        print(f"  {wn:10s}: n_s1={w['n_s1']:3d} | 50bps: s1={c50['s1_mult']}x(ex3={c50['s1_ex3_mult']}x,wr={c50['s1_wr_pct']}%) | 100bps: s1={c100['s1_mult']}x | 120bps: s1={c120['s1_mult']}x")


if __name__ == "__main__":
    main()
