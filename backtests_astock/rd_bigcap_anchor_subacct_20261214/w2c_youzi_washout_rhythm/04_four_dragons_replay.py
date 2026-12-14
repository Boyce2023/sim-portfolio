#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""04_four_dragons_replay.py — Trade-by-trade 2026.10-2026.12 replay for 002086/000530/002242/600410."""
from __future__ import annotations

import os, sys, time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

W2C_DIR = Path(__file__).resolve().parent
if str(W2C_DIR) not in sys.path:
    sys.path.insert(0, str(W2C_DIR))

import _w2c_common as w2c  # noqa: E402
import _w2c_sim as w2s  # noqa: E402


def main() -> None:
    t0 = time.time()
    cand = pd.read_parquet(W2C_DIR / "washout_panel_pit.parquet")
    panel = w2s.load_panel_dict()
    targets = ["002086", "000530", "002242", "600410"]
    sub = cand[cand["code6"].isin(targets) & (cand["date"] >= "2026-10-01") & cand["buyable_open"]].copy()
    sub["w_union"] = (sub["t1_ret"] <= -0.03) | ((sub["t1_high_ret"] - sub["t1_ret"] >= 0.06) & (sub["t1_ret"] < 0.0))
    sub = sub[sub["w_union"] & sub["open_ret"].between(-0.005, 0.055)].sort_values(["code6", "date"])

    # Load 5m for these 4 stocks if available
    need_pairs, op_map, cl_map = set(), {}, {}
    for r in sub.itertuples(index=False):
        stk = panel.get(r.code6)
        b0 = stk["d2i"].get(r.date) if stk else None
        if b0 is not None:
            for off in range(0, 6):
                if b0 + off < len(stk["dates"]):
                    dk = stk["dates"][b0 + off]
                    need_pairs.add((r.code6, dk))
                    op_map[(r.code6, dk)] = float(stk["open"][b0 + off])
                    cl_map[(r.code6, dk)] = float(stk["close"][b0 + off])
    bars_5m = w2c.load_verified_5m_bars(need_pairs, op_map, cl_map)

    rows = []
    for r in sub.itertuples(index=False):
        stk = panel[r.code6]
        e1 = w2s.sim_trade_daily(stk, r.date, float(r.open), "E1_ZT", 0.0080)
        e4 = w2s.sim_trade_daily(stk, r.date, float(r.open), "E4_T3C", 0.0080)
        e2 = w2s.sim_trade_5m(stk, bars_5m, r.code6, r.date, float(r.open), "E2_Youzi5m", 0.0080)
        if not e1["ok"]:
            continue
        b0 = stk["d2i"][r.date]
        rows.append({
            "code6": r.code6, "name": r.name, "sig_date": r.t1_date, "buy_date": r.date,
            "t1_ds_zt": int(r.t1_ds_zt), "t1_ret%": round(float(r.t1_ret) * 100, 1),
            "t0_open%": round(float(r.open_ret) * 100, 1), "t0_zt": bool(stk["is_zt"][b0]),
            "above_ma20": bool(r.above_ma20), "a14": bool(r.a14_pass),
            "ov_shigh": bool(r.ov_univ_shigh_d1), "ov_abn": bool(r.ov_abn12 or r.ov_c3_a14 or r.ov_m5b_a14),
            "e1_exit": e1["exit_date"], "e1_ret%": round(e1["net_ret_080"] * 100, 2),
            "e2_hhmm": e2["exit_hhmm"], "e2_ret%": round(e2["net_ret_080"] * 100, 2),
            "e4_t3_ret%": round(e4["net_ret_080"] * 100, 2) if e4["ok"] else np.nan,
            "has_5m_t1": (r.code6, stk["dates"][min(b0 + 1, len(stk["dates"]) - 1)]) in bars_5m,
        })
    df_out = pd.DataFrame(rows)
    df_out.to_csv(W2C_DIR / "_cache_four_dragons_replay.csv", index=False)
    print(f"=== FOUR DRAGONS 2026.10-12 WASHOUT REPLAY (n={len(df_out)}) ===")
    print(df_out.to_string(index=False))
    print(f"\n[04_four_dragons_replay DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
