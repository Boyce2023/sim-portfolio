#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""03_build_y3_y4_deliverables.py — Finalize y3_y4_matrix.csv, y3_y4_trades.parquet, and 5m matched audit."""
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

W2B_DIR = Path("sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w2b_long_life_waves")
Y_DIR = Path("sim-portfolio/backtests_astock/rd_youzi_full_playbook_20261214/w2_ditian_and_zhaban")
for d in (str(W2B_DIR), str(Y_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

from _w2b_eval import eval_w2b_window, pick_nslot_fifo, rand_order_p10  # noqa: E402
from _w2b_sim import load_verified_5m_bars  # noqa: E402
from _y3_y4_sim import WINDOWS_Y, load_cal_c300, load_panel_dict, sim_y_exit  # noqa: E402

POOL_PQ = Y_DIR / "y3_y4_pit_pool.parquet"


def audit_y4a_5m_matched(p: pd.DataFrame, panel: dict[str, dict[str, Any]]) -> None:
    """Strict same-sample 5m exit comparison (E2_Youzi5m vs E1_ZT on has_5m D+1 bars only)."""
    a14 = p["a14_pass"].fillna(False)
    no_ov = (~p["ov_s5_all"].fillna(False)) & (~p["ov_sabn12"].fillna(False)) & (~p["ov_c3"].fillna(False)) & (~p["ov_m5b"].fillna(False))
    m = p["cand_y4a"].fillna(False) & a14 & no_ov & (p["t1_ret"] < 0.0) & (p["t1_amt_yi"] >= 10.0) & p["t0_open_ret"].between(0.005, 0.06)
    sub = p[m].copy()
    sfc = pd.read_parquet("sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet",
                          columns=["date", "code6", "open", "close", "pre_close", "qfq_factor", "is_zt"],
                          filters=[("code6", "in", sub["code6"].unique().tolist()), ("date", ">=", "2021-11-01")])
    op_m = {(str(d), str(c)): float(o) for d, c, o in zip(sfc["date"], sfc["code6"], sfc["open"])}
    cl_m = {(str(d), str(c)): float(cl) for d, c, cl in zip(sfc["date"], sfc["code6"], sfc["close"])}
    need_p = set()
    d1_map = {}
    for r in sub.itertuples(index=False):
        stk = panel.get(r.code6)
        if stk is None:
            continue
        b0 = stk["d2i"].get(str(r.date))
        if b0 is not None and b0 + 1 < len(stk["dates"]):
            d1 = stk["dates"][b0 + 1]
            d1_map[(str(r.code6), str(r.date))] = d1
            need_p.add((str(r.code6), d1))
    # swap key order to (c6, date)
    op_c = {(c, d): v for (d, c), v in op_m.items()}
    cl_c = {(c, d): v for (d, c), v in cl_m.items()}
    bars = load_verified_5m_bars(need_p, op_c, cl_c)
    e1_list, e2_list = [], []
    for r in sub.itertuples(index=False):
        c6, bd = str(r.code6), str(r.date)
        d1 = d1_map.get((c6, bd))
        if not d1 or (c6, d1) not in bars:
            continue
        stk = panel[c6]
        b0 = stk["d2i"][bd]
        r_e1 = sim_y_exit(stk, bd, "E1_ZT", 0.0080)
        if not r_e1.get("ok"):
            continue
        # E2_Youzi5m: if T not ZT, check D1 5m: after 10:00 if high_ret-close_ret>=4% or close<vwap -> next bar open; else D1 close
        if bool(stk["is_zt"][b0]):
            e2_ret = r_e1["net_ret_080"]
        else:
            bmat = bars[(c6, d1)]
            qf0, qf1 = float(stk["qfq"][b0]), float(stk["qfq"][b0 + 1])
            buy_adj = float(r.t0_open) / (qf0 if qf0 > 0 else 1.0)
            cum_v = np.cumsum(bmat[:, 5])
            cum_a = np.cumsum(bmat[:, 6])
            vwap = np.where(cum_v > 0, cum_a / cum_v, bmat[:, 4])
            pk = np.maximum.accumulate(bmat[:, 2])
            sell_px = float(stk["close"][b0 + 1])
            for idx in range(6, 46):  # >= 10:00
                if (pk[idx] - bmat[idx, 4]) / pk[idx] >= 0.04 or bmat[idx, 4] < vwap[idx]:
                    sell_px = float(bmat[idx + 1, 1])
                    break
            e2_ret = ((sell_px / (qf1 if qf1 > 0 else 1.0)) / buy_adj) * 0.992 - 1.0
        e1_list.append(r_e1["net_ret_080"])
        e2_list.append(e2_ret)
    print(f"5m D+1 coverage on Y4a_GZB_Amt10: {len(e1_list)}/{len(sub)} ({len(e1_list)/max(len(sub),1)*100:.1f}%)")
    if e1_list:
        print(f"  Same-sample 80bps: E1_ZT avg={np.mean(e1_list)*100:+.2f}% | E2_Youzi5m avg={np.mean(e2_list)*100:+.2f}% | diff={(np.mean(e2_list)-np.mean(e1_list))*100:+.2f}%")


def _extra_specs(p: pd.DataFrame) -> list[tuple[str, str, pd.Series, pd.Series, list[str]]]:
    a14 = p["a14_pass"].fillna(False)
    y4a = p["cand_y4a"].fillna(False) & a14 & (p["t1_ret"] < 0.0) & (p["t1_amt_yi"] >= 10.0)
    sc = p["t1_amt_yi"]
    o10_60 = p["t0_open_ret"].between(0.01, 0.06)
    return [
        ("Y4a_GZB_10_O10_60", "Y4a", y4a & o10_60, sc, ["E1_ZT", "T1_C", "T3_C"]),
        ("Y4a_GZB_10_O10_60_MktGE13T", "Y4a", y4a & o10_60 & (p["t1_mkt_amt_yi"] >= 13000.0), sc, ["E1_ZT", "T1_C"]),
        ("Y4a_GZB_10_O10_60_MktLT13T", "Y4a", y4a & o10_60 & (p["t1_mkt_amt_yi"] < 13000.0), sc, ["E1_ZT", "T1_C"]),
    ]


def main() -> None:
    t0 = time.time()
    import importlib.util
    spec_m = importlib.util.spec_from_file_location("mine02", str(Y_DIR / "02_mine_y3_y4.py"))
    m02 = importlib.util.module_from_spec(spec_m)
    spec_m.loader.exec_module(m02)
    p = pd.read_parquet(POOL_PQ)
    panel = load_panel_dict()
    cal, c3 = load_cal_c300()
    audit_y4a_5m_matched(p, panel)

    specs = m02.build_specs(p) + _extra_specs(p)
    ov_cols = ["ov_s5_all", "ov_s1to2", "ov_s2to3", "ov_s3to4", "ov_s4to5", "ov_shigh", "ov_s20cm", "ov_sabn12", "ov_c3", "ov_m5b", "ov_duli4b", "ov_duli20cm", "ov_core30", "ov_l52"]
    ovs = {k: p[k].fillna(False).to_numpy(bool) for k in ov_cols}
    any_act = ovs["ov_s5_all"] | ovs["ov_sabn12"] | ovs["ov_c3"] | ovs["ov_m5b"]
    dts, c6s, nms = p["date"].astype(str).to_numpy(), p["code6"].astype(str).to_numpy(), p["name"].astype(str).to_numpy()

    save_trd_sids = {"Y3a_10cm_LB1_HighOpen", "Y3a_TouchDT_HighOpen", "Y3b_Deep8_FlatRed", "Y4a_GreenZB_Amt10", "Y4a_GZB_10_O10_60", "Y4a_RedZB_All", "Y4b_10cm_LB3_Div_HighO", "Y4b_10cm_LB1_Turn40_HighO"}
    sim_cache: dict[tuple[str, str, str], dict[str, Any]] = {}
    rows, trd_list = [], []
    for sid, fam, m, sc, exits in specs:
        idx = np.where(m.fillna(False).to_numpy(bool))[0]
        sc_arr = sc.fillna(0.0).to_numpy(float)
        for ex in exits:
            recs = []
            for i in idx:
                key = (dts[i], c6s[i], ex)
                if key not in sim_cache:
                    stk = panel.get(c6s[i])
                    if stk is not None:
                        res = sim_y_exit(stk, dts[i], ex, 0.0080)
                        if res.get("ok"):
                            sim_cache[key] = res
                res = sim_cache.get(key)
                if res is None:
                    continue
                rd = {"strategy_id": sid, "family": fam, "exit_mode": ex, "buy_date": dts[i], "buy_hhmm": 925, "buy_px": res["buy_px"],
                      "exit_date": res["exit_date"], "exit_hhmm": res["exit_hhmm"], "sell_px": res["sell_px"], "exit_reason": res["exit_reason"],
                      "hold_days": res["hold_days"], "code6": c6s[i], "name": nms[i], "score": float(sc_arr[i]), "gross_ret": res["gross_ret"],
                      "net_ret_080": res["net_ret_080"], "net_ret_120": round((1 + res["gross_ret"]) * 0.988 - 1, 6),
                      "net_ret_150": round((1 + res["gross_ret"]) * 0.985 - 1, 6), "net_ret_200": round((1 + res["gross_ret"]) * 0.980 - 1, 6),
                      "mtm_pairs_json": res["mtm_pairs_json"], "any_act": bool(any_act[i])}
                for k in ov_cols:
                    rd[k] = bool(ovs[k][i])
                recs.append(rd)
            tdf = pd.DataFrame(recs)
            if tdf.empty:
                continue
            if sid in save_trd_sids:
                p1_ex = set(zip(pick_nslot_fifo(tdf[~tdf["any_act"]], 1)["buy_date"], pick_nslot_fifo(tdf[~tdf["any_act"]], 1)["code6"])) if not tdf[~tdf["any_act"]].empty else set()
                p2_ex = set(zip(pick_nslot_fifo(tdf[~tdf["any_act"]], 2)["buy_date"], pick_nslot_fifo(tdf[~tdf["any_act"]], 2)["code6"])) if not tdf[~tdf["any_act"]].empty else set()
                tdf["slot1_ex_active"] = [(b, c) in p1_ex for b, c in zip(tdf["buy_date"], tdf["code6"])]
                tdf["slot2_ex_active"] = [(b, c) in p2_ex for b, c in zip(tdf["buy_date"], tdf["code6"])]
                trd_list.append(tdf)
            for mode_lbl, sub_df in [("FULL", tdf), ("EX_ACTIVE", tdf[~tdf["any_act"]])]:
                if len(sub_df) < 10 and mode_lbl == "EX_ACTIVE":
                    continue
                for n_sl in (1, 2):
                    rec: dict[str, Any] = {"strategy_id": sid, "family": fam, "exit_mode": ex, "dedup_mode": mode_lbl, "slots": n_sl, "raw_n": len(sub_df)}
                    for k in ov_cols:
                        rec[f"{k}%"] = round(float(sub_df[k].mean() * 100.0), 1)
                    for wn, lo, hi in WINDOWS_Y:
                        mw = eval_w2b_window(sub_df, cal, c3, lo, hi, n_slots=n_sl)
                        for mk in ("exec_n", "wr%", "dew80%", "avg80%", "plr", "nav80", "nav120", "nav150", "nav200", "ex300_120", "mdd80%", "exTop1", "exTop3", "exTop5", "exTopStk"):
                            rec[f"{wn}_{mk}"] = mw[mk]
                    if sid.startswith("Y4a_GZB") or sid in {"Y3a_10cm_LB1_HighOpen", "Y4b_10cm_LB3_Div_HighO"}:
                        p10_5, _, w_5 = rand_order_p10(sub_df, cal, "2021-11-01", "2026-12-11", n_sl, 120.0, 200)
                        p10_2, _, w_2 = rand_order_p10(sub_df, cal, "2025-01-01", "2026-12-11", n_sl, 120.0, 200)
                        rec["rand5Y_p10_120"], rec["rand5Y_win%"], rec["rand25_p10_120"], rec["rand25_win%"] = round(p10_5, 4), w_5, round(p10_2, 4), w_2
                    rows.append(rec)

    pd.DataFrame(rows).to_csv(Y_DIR / "y3_y4_matrix.csv", index=False)
    pd.concat(trd_list, ignore_index=True).to_parquet(Y_DIR / "y3_y4_trades.parquet", index=False)
    print(f"Saved y3_y4_matrix.csv ({len(rows)} rows) and y3_y4_trades.parquet in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
