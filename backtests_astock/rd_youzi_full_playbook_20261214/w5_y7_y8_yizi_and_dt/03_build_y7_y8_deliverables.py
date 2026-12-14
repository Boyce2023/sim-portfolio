#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""03_build_y7_y8_deliverables.py — Build final y7_y8_matrix.csv and y7_y8_trades.parquet."""
from __future__ import annotations

import importlib.util, os, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

W2B_DIR = Path("sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w2b_long_life_waves")
W5_DIR = Path("sim-portfolio/backtests_astock/rd_youzi_full_playbook_20261214/w5_y7_y8_yizi_and_dt")
for d in (str(W2B_DIR), str(W5_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

from _w2b_eval import eval_w2b_window, pick_nslot_fifo, rand_order_p10  # noqa: E402
from _y7_y8_sim import WINDOWS_Y, load_cal_c300, load_panel_dict, sim_y_exit  # noqa: E402

POOL_PQ = W5_DIR / "y7_y8_pit_pool.parquet"


def main() -> None:
    t0 = time.time()
    sm = importlib.util.spec_from_file_location("m02_w5", str(W5_DIR / "02_mine_y7_y8.py"))
    m02 = importlib.util.module_from_spec(sm)
    sm.loader.exec_module(m02)
    p = pd.read_parquet(POOL_PQ)
    panel, (cal, c3) = load_panel_dict(), load_cal_c300()
    a14 = p["a14_pass"].fillna(False)
    extra = [
        ("Y8_SDT_PrevStk2_M1_6", "Y8", p["cand_y8"] & a14 & p["t1_close_at_dt"] & (p["t1_prev_streak"] >= 2) & p["t0_open_ret"].between(-0.01, 0.06), p["t1_amt_yi"], ["E1_ZT", "T1_C"]),
        ("Y7a_YZ3p_All_M1_4", "Y7a", p["cand_y7"] & a14 & p["t1_is_zt"] & (p["t2_yizi_streak"] >= 3) & p["t0_open_ret"].between(-0.01, 0.04), p["t1_amt_yi"], ["E1_ZT", "T1_C"]),
        ("Y7b_0_6", "Y7b", p["cand_y7"] & a14 & (~p["t1_is_zt"]) & p["t0_open_ret"].between(0.0, 0.06), p["t1_amt_yi"], ["E1_ZT", "T1_C"]),
    ]
    specs = m02.build_specs(p) + extra
    ov_cols = ["ov_s5_all", "ov_s1to2", "ov_s2to3", "ov_s3to4", "ov_s4to5", "ov_shigh", "ov_s20cm", "ov_sabn12", "ov_c3", "ov_m5b", "ov_duli4b", "ov_duli20cm", "ov_core30", "ov_l52", "ov_y4a", "ov_y5"]
    ovs = {k: p[k].fillna(False).to_numpy(bool) for k in ov_cols}
    any_act = ovs["ov_s5_all"] | ovs["ov_sabn12"] | ovs["ov_c3"] | ovs["ov_m5b"] | ovs["ov_y4a"] | ovs["ov_y5"]
    dts, c6s, nms = p["date"].astype(str).to_numpy(), p["code6"].astype(str).to_numpy(), p["name"].astype(str).to_numpy()

    save_sids = {"Y8_SDT_Amt10_1_6", "Y8_SDT_PrevStk2_M1_6", "Y8_20cm_Dr14_Amt10_1_7", "Y8_TDT7_Gene2_Amt10_1_6", "Y8_Dr8_10cm_Gene2_Amt10_1_6", "Y7a_10cm_YZ2p_T20_M1_4", "Y7a_YZ3p_All_M1_4", "Y7b_All_1_6", "Y7b_All_M1_4", "Y8_SDT_NegCtrl"}
    sim_cache, rows, trd_list = {}, [], []
    for sid, fam, m, sc, exits in specs:
        idx, sc_arr = np.where(m.fillna(False).to_numpy(bool))[0], sc.fillna(0.0).to_numpy(float)
        for ex in exits:
            recs = []
            for i in idx:
                key = (dts[i], c6s[i], ex)
                if key not in sim_cache and panel.get(c6s[i]) is not None:
                    res = sim_y_exit(panel[c6s[i]], dts[i], ex, 0.0080)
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
            if sid in save_sids:
                ex_sub = tdf[~tdf["any_act"]]
                p1 = set(zip(pick_nslot_fifo(ex_sub, 1)["buy_date"], pick_nslot_fifo(ex_sub, 1)["code6"])) if not ex_sub.empty else set()
                tdf["slot1_ex_active"] = [(b, c) in p1 for b, c in zip(tdf["buy_date"], tdf["code6"])]
                trd_list.append(tdf)
            for mode_lbl, sub_df in [("FULL", tdf), ("EX_ACTIVE", tdf[~tdf["any_act"]])]:
                if len(sub_df) < 5 and mode_lbl == "EX_ACTIVE":
                    continue
                for n_sl in (1, 2):
                    rec: dict[str, Any] = {"strategy_id": sid, "family": fam, "exit_mode": ex, "dedup_mode": mode_lbl, "slots": n_sl, "raw_n": len(sub_df)}
                    for k in ov_cols:
                        rec[f"{k}%"] = round(float(sub_df[k].mean() * 100.0), 1)
                    for wn, lo, hi in WINDOWS_Y:
                        mw = eval_w2b_window(sub_df, cal, c3, lo, hi, n_slots=n_sl)
                        for mk in ("exec_n", "wr%", "dew80%", "avg80%", "plr", "nav80", "nav120", "nav150", "nav200", "ex300_120", "mdd80%", "exTop1", "exTop3", "exTop5", "exTopStk"):
                            rec[f"{wn}_{mk}"] = mw[mk]
                    if sid in save_sids:
                        p10_5, _, w_5 = rand_order_p10(sub_df, cal, "2021-11-01", "2026-12-11", n_sl, 120.0, 200)
                        p10_2, _, w_2 = rand_order_p10(sub_df, cal, "2025-01-01", "2026-12-11", n_sl, 120.0, 200)
                        rec["rand5Y_p10_120"], rec["rand5Y_win%"], rec["rand25_p10_120"], rec["rand25_win%"] = round(p10_5, 4), w_5, round(p10_2, 4), w_2
                    rows.append(rec)

    pd.DataFrame(rows).to_csv(W5_DIR / "y7_y8_matrix.csv", index=False)
    pd.concat(trd_list, ignore_index=True).to_parquet(W5_DIR / "y7_y8_trades.parquet", index=False)
    print(f"Saved y7_y8_matrix.csv ({len(rows)} rows) and y7_y8_trades.parquet in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
