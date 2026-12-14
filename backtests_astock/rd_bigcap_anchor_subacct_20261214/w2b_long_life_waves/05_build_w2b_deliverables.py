#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""05_build_w2b_deliverables.py — Build final long_life_waves_matrix.csv, trades parquet, and 8-dragon summary."""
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
if str(W2B_DIR) not in sys.path:
    sys.path.insert(0, str(W2B_DIR))

from _w2b_sim import WINDOWS_W2B, load_cal_hs300_full, load_l60_panel_dict, load_verified_5m_bars, sim_w2b_exit  # noqa: E402
from _w2b_eval import eval_w2b_window, pick_nslot_fifo, rand_order_p10  # noqa: E402

POOL_PQ = W2B_DIR / "l60_long_life_pit.parquet"
EIGHT = ["002242", "002086", "000530", "600410", "002361", "605179", "000678", "600664"]


def build_combined_matrix() -> None:
    d_csv = pd.read_csv(W2B_DIR / "_cache_w1_w4_w5_daily.csv")
    m_csv = pd.read_csv(W2B_DIR / "_cache_w2b_w3_w5_5m.csv")
    d_csv["data_source"] = "daily_100pct"
    m_csv["data_source"] = "verified_5m_6.4pct_biased"
    comb = pd.concat([d_csv, m_csv], ignore_index=True)
    comb["verdict"] = "FAIL"
    comb["era_scope"] = "FAIL_ALL_5Y_AND_25_26"
    comb.to_csv(W2B_DIR / "long_life_waves_matrix.csv", index=False)
    print(f"Saved long_life_waves_matrix.csv: {len(comb)} rows")


def build_auditable_trades_and_append_8dragons() -> None:
    t0 = time.time()
    p = pd.read_parquet(POOL_PQ)
    panel = load_l60_panel_dict()
    cal, c3 = load_cal_hs300_full()

    bo = p["t0_buyable_open"].fillna(False)
    a14 = p["a14_pass"].fillna(False)
    is_20 = p["mkt"] == "20cm"
    big_y = (~p["t1_is_zt"].fillna(False)) & (p["t1_vol_ratio_5d"] >= 1.2) & (((~is_20) & p["t1_ret"].between(0.04, 0.095)) | (is_20 & p["t1_ret"].between(0.06, 0.18)))
    near_ma = p["t1_dist_ma10"].between(-0.03, 0.04) | p["t1_dist_ma20"].between(-0.03, 0.05)

    daily_rep = [
        ("W1_BoxBreak_MA20_A14", "W1", bo & a14 & p["t1_is_zt"].fillna(False) & (p["t2_days_since_zt"] >= 5) & (p["t1_dist_ma20"] > 0) & (p["t1_adj_close"] > p["t1_high_20d_prev"]), "T3_C"),
        ("W1_PoolB_BigCap_A14", "W1", bo & a14 & p["in_pool_B"].fillna(False) & p["t1_is_zt"].fillna(False) & (p["t2_days_since_zt"] >= 5), "ZT_LOCK_C"),
        ("W2a_TrendAccel_AB", "W2a", bo & a14 & p["t1_days_since_zt"].between(5, 60) & big_y & (p["t1_ret_5d"] >= 0.0) & (p["t1_dist_ma20"] > 0) & p["t0_open_ret"].between(-0.02, 0.035), "T3_C"),
        ("W2a_DeepBounce_AB", "W2a", bo & a14 & p["t1_days_since_zt"].between(5, 60) & big_y & (p["t1_ret_5d"] <= -0.05) & p["t0_open_ret"].between(-0.02, 0.035), "T5_C"),
        ("W4_ModYang_MA_D5_60", "W4", bo & a14 & p["t1_days_since_zt"].between(5, 60) & near_ma & (p["t1_dd_from_20d_high"] <= -0.05) & p["t1_is_yang"].fillna(False) & p["t1_ret"].between(0.005, 0.045) & p["t0_open_ret"].between(-0.02, 0.03), "T3_C"),
        ("W5a_NRev_PoolB", "W5a", bo & a14 & p["in_pool_B"].fillna(False) & p["t1_days_since_zt"].between(3, 45) & (p["t1_ret"] <= -0.04) & p["t0_open_ret"].between(0.01, 0.05), "T3_C"),
    ]
    all_tr: list[pd.DataFrame] = []
    rand_rows = []
    for sid, fam, m, ex in daily_rep:
        sub = p[m.fillna(False)].copy()
        recs = []
        for r in sub.itertuples(index=False):
            stk = panel.get(r.code6)
            if stk is None:
                continue
            res = sim_w2b_exit(stk, str(r.date), float(r.t0_open), 925, ex, 0.0080, False)
            if res.get("ok"):
                gr = float(res["gross_ret"])
                recs.append({
                    "strategy_id": sid, "family": fam, "verdict": "FAIL", "exit_mode": ex,
                    "code6": r.code6, "name": r.name, "mkt": r.mkt, "signal_date": str(r.t1_date),
                    "buy_date": str(r.date), "buy_hhmm": 925, "sell_date": res["exit_date"], "exit_date": res["exit_date"],
                    "exit_hhmm": res["exit_hhmm"], "buy_px": res["buy_px"], "sell_px": res["sell_px"],
                    "exit_reason": res["exit_reason"], "hold_days": res["hold_days"], "gross_ret": gr,
                    "net_ret_080": (1 + gr) * 0.992 - 1, "net_ret_120": (1 + gr) * 0.988 - 1,
                    "net_ret_150": (1 + gr) * 0.985 - 1, "net_ret_200": (1 + gr) * 0.980 - 1,
                    "score": float(r.t1_amt_yi), "ov_s5": bool(r.ov_s5), "ov_sabn12": bool(r.ov_sabn12),
                    "ov_c3": bool(r.ov_c3), "ov_m5b": bool(r.ov_m5b), "mtm_pairs_json": res["mtm_pairs_json"],
                })
        td = pd.DataFrame(recs)
        if td.empty:
            continue
        p1 = pick_nslot_fifo(td, 1)
        p2 = pick_nslot_fifo(td, 2)
        k1 = set(zip(p1["buy_date"], p1["code6"])) if not p1.empty else set()
        k2 = set(zip(p2["buy_date"], p2["code6"])) if not p2.empty else set()
        td["slot_1_picked"] = [((d, c) in k1) for d, c in zip(td["buy_date"], td["code6"])]
        td["slot_2_picked"] = [((d, c) in k2) for d, c in zip(td["buy_date"], td["code6"])]
        all_tr.append(td)
        p10, med, wp = rand_order_p10(td, cal, "2025-01-01", "2026-12-11", 1, 120.0, 200)
        rand_rows.append((sid, ex, len(td), p10, med, wp))

    tr_out = pd.concat(all_tr, ignore_index=True)
    tr_out.to_parquet(W2B_DIR / "long_life_waves_trades.parquet", index=False, compression="zstd")
    print(f"Saved long_life_waves_trades.parquet ({len(tr_out)} rows) in {time.time()-t0:.1f}s")
    for row in rand_rows:
        print(f"  rand120 E25_26 {row[0]:24s} ({row[1]}): n={row[2]:4d}, p10={row[3]:.3f}x, med={row[4]:.3f}x, win={row[5]:.1f}%")

    # Append W1..W5 8-dragon summary to eight_dragons_case_study.md
    app_lines = ["\n## 八大高标 2025 至 2026 机械策略（W1/W2a/W4/W5a）单票触发与盈亏汇总（80bps，仅作事后样本解剖）\n",
                 "| 策略 | 八票合计笔数 | 胜率 | 均益 | 单票拆解（代码：笔数 / 复利 / 代表交易进出） |",
                 "|---|---:|---:|---:|---|"]
    t25 = tr_out[(tr_out["buy_date"] >= "2025-01-01") & tr_out["code6"].isin(EIGHT)]
    for sid in ["W1_BoxBreak_MA20_A14", "W2a_TrendAccel_AB", "W4_ModYang_MA_D5_60", "W5a_NRev_PoolB"]:
        sub = t25[t25["strategy_id"] == sid]
        if sub.empty:
            app_lines.append(f"| `{sid}` | 0 | 0.0% | 0.00% | 无触发 |")
            continue
        r = sub["net_ret_080"].to_numpy(float)
        parts = []
        for c6 in EIGHT:
            sc = sub[sub["code6"] == c6]
            if sc.empty:
                continue
            comp = (np.prod(1.0 + sc["net_ret_080"].to_numpy(float)) - 1.0) * 100.0
            ex_s = "; ".join(f"{x.buy_date}->{x.sell_date}({x.net_ret_080*100:+.1f}%)" for x in sc.head(2).itertuples())
            parts.append(f"{c6}:{len(sc)}笔({comp:+.1f}%)[{ex_s}]")
        app_lines.append(f"| `{sid}` | {len(r)} | {(r>0).mean()*100:.1f}% | {r.mean()*100:+.2f}% | {'；'.join(parts)} |")
    with open(W2B_DIR / "eight_dragons_case_study.md", "a", encoding="utf-8") as f:
        f.write("\n".join(app_lines) + "\n")
    print("Appended W1..W5 summary to eight_dragons_case_study.md")


if __name__ == "__main__":
    build_combined_matrix()
    build_auditable_trades_and_append_8dragons()
