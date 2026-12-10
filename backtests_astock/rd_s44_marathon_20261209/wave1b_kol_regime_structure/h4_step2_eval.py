#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""h4_step2_eval.py — Evaluate H4 (sector opening yizi + turnover core) across 4 epochs, splits, plateau & S4.3 overlap."""
from __future__ import annotations
import os, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
SIM = OUT_DIR.parent.parent.parent
C_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
for p in (OUT_DIR, SIM / "scripts", C_DIR, YF_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _w1b_lib as lib  # noqa: E402


def eval_variant(df: pd.DataFrame, mask: np.ndarray, name: str, exit_mode: str, cal: list[str], c300: np.ndarray,
                 s43_keys: set[tuple[str, str]], s43_days: set[str]) -> dict:
    sub = df[mask].copy()
    if exit_mode == "d2":
        sub["ret_80"] = sub["ret_d2_80"]; sub["ret_30"] = sub["ret_d2_30"]
        sub["exit_date"] = sub["ed_d2"]; sub["exit_hhmm"] = sub["eh_d2"]
    elif exit_mode == "zt":
        sub["ret_80"] = sub["ret_zt_80"]; sub["ret_30"] = sub["ret_zt_30"]
        sub["exit_date"] = sub["ed_zt"]; sub["exit_hhmm"] = sub["eh_zt"]
    else:
        sub["ret_80"] = sub["ret_d5_80"]; sub["ret_30"] = sub["ret_d5_30"]
        sub["exit_date"] = sub["ed_d5"]; sub["exit_hhmm"] = sub["eh_d5"]
    sub = sub[sub["ret_80"].notna()].copy()
    sub["rank_val"] = sub["t1_amt_yi"].fillna(0.0)
    # Overlap with S4.3
    top1 = sub.sort_values(["buy_date", "rank_val"], ascending=[True, False]).drop_duplicates("buy_date", keep="first")
    ov_stk = sum((r.buy_date, r.code6) in s43_keys for r in top1.itertuples(index=False))
    ov_day = sum(r.buy_date in s43_days for r in top1.itertuples(index=False))

    e_all80 = lib.eval_trades_d15(sub, cal, c300, "2021-01-01", "2026-12-08", "ret_80")
    e_all30 = lib.eval_trades_d15(sub, cal, c300, "2021-01-01", "2026-12-08", "ret_30")
    ep_res = {}
    for ep_nm, lo, hi in lib.EPOCHS:
        ep_res[ep_nm] = lib.eval_trades_d15(sub, cal, c300, lo, hi, "ret_80")
    pos4 = all(ep_res[ep]["top1_n"] > 0 and ep_res[ep]["top1_mean"] > 0 for ep, _, _ in lib.EPOCHS)
    pos4_sl = all(ep_res[ep]["slot_n"] > 0 and ep_res[ep]["slot_mean"] > 0 for ep, _, _ in lib.EPOCHS)
    return {
        "name": name, "exit": exit_mode, "n_all": len(sub), "top1_n": e_all80["top1_n"],
        "top1_wr": e_all80["top1_wr"], "top1_mean80": e_all80["top1_mean"], "top1_mean30": e_all30["top1_mean"],
        "top1_nav80": e_all80["top1_nav"], "top1_ex3_nav80": e_all80["top1_ex3_nav"],
        "ew_nav80": e_all80["ew_nav"], "slot_n": e_all80["slot_n"],
        "slot_nav80": e_all80["slot_nav"], "slot_ex3_nav80": e_all80["slot_ex3_nav"],
        "slot_mdd80": e_all80["slot_mdd"], "slot_cal80": e_all80["slot_cal"],
        "slot_ex300_pp": e_all80["slot_ex300_pp"],
        "ov_stk_pct": round(ov_stk / max(1, len(top1)) * 100, 1),
        "ov_day_pct": round(ov_day / max(1, len(top1)) * 100, 1),
        "pos4_top1": pos4, "pos4_slot": pos4_sl,
        "e21_24_n": ep_res["2021-2024"]["top1_n"], "e21_24_m": ep_res["2021-2024"]["top1_mean"], "e21_24_nav": ep_res["2021-2024"]["top1_nav"],
        "e25_n": ep_res["2025"]["top1_n"], "e25_m": ep_res["2025"]["top1_mean"], "e25_nav": ep_res["2025"]["top1_nav"],
        "e26a_n": ep_res["2026.01-09"]["top1_n"], "e26a_m": ep_res["2026.01-09"]["top1_mean"], "e26a_nav": ep_res["2026.01-09"]["top1_nav"],
        "e26b_n": ep_res["2026.10.15-12.08"]["top1_n"], "e26b_m": ep_res["2026.10.15-12.08"]["top1_mean"], "e26b_nav": ep_res["2026.10.15-12.08"]["top1_nav"],
    }


def main() -> None:
    t0 = time.time()
    cal, _, c300 = lib.load_cal_and_c300()
    df = pd.read_parquet(OUT_DIR / "_cache_h4.parquet")
    bundle = pickle.load(open(C_DIR / "_cache/s41_11strat_datasets.pkl", "rb"))
    d_s43 = bundle["df30_9"]
    d_s43_act = d_s43[(~d_s43["is_untrig"].fillna(False)) & (d_s43["strategy"] != "jiushi")].copy()
    s43_keys = set(zip(d_s43_act["buy_date"].astype(str).str[:10], d_s43_act["code6"].astype(str).str.zfill(6)))
    s43_days = set(d_s43_act["buy_date"].astype(str).str[:10])

    hyg = (~df["t1_tox"].fillna(False)) & (~df["t1_zdjk"].fillna(False)) & (df["t1_halt"].fillna(0) == 0)
    m_10 = df["mkt"].isin(["SH10", "SZ10"])
    m_20 = df["mkt"] == "20cm"
    m_yzt = df["t1_is_zt"].fillna(False)
    m_nzt = ~m_yzt

    # Define sector specs
    sec_specs = [
        ("SW2_op1_rkA1_8", (df["sw_opzt"].fillna(0) >= 1) & (df["sw_rk_all"].fillna(99) <= 1) & (df["t1_amt_yi"] >= 8)),
        ("SW2_op1_rkA2_8", (df["sw_opzt"].fillna(0) >= 1) & (df["sw_rk_all"].fillna(99) <= 2) & (df["t1_amt_yi"] >= 8)),
        ("SW2_op1_rkB1_8", (df["sw_opzt"].fillna(0) >= 1) & (df["sw_rk_buy"].fillna(99) <= 1) & (df["t1_amt_yi"] >= 8)),
        ("SW2_op2_rkB2_8", (df["sw_opzt"].fillna(0) >= 2) & (df["sw_rk_buy"].fillna(99) <= 2) & (df["t1_amt_yi"] >= 8)),
        ("SW2_op1_rkB2_15", (df["sw_opzt"].fillna(0) >= 1) & (df["sw_rk_buy"].fillna(99) <= 2) & (df["t1_amt_yi"] >= 15)),
        ("KT1_op1_rkB1_8", (df["kt1_opzt"].fillna(0) >= 1) & (df["kt1_rk_buy"].fillna(99) <= 1) & (df["t1_amt_yi"] >= 8)),
        ("KT1_op1_rkB2_8", (df["kt1_opzt"].fillna(0) >= 1) & (df["kt1_rk_buy"].fillna(99) <= 2) & (df["t1_amt_yi"] >= 8)),
        ("KT1_op2_rkB2_8", (df["kt1_opzt"].fillna(0) >= 2) & (df["kt1_rk_buy"].fillna(99) <= 2) & (df["t1_amt_yi"] >= 8)),
        ("KT1_op1_rkB2_15", (df["kt1_opzt"].fillna(0) >= 1) & (df["kt1_rk_buy"].fillna(99) <= 2) & (df["t1_amt_yi"] >= 15)),
        ("K60_op1_rkB1_8", (df["k60_opzt"].fillna(0) >= 1) & (df["k60_rk_buy"].fillna(99) <= 1) & (df["t1_amt_yi"] >= 8)),
        ("K60_op1_rkB2_8", (df["k60_opzt"].fillna(0) >= 1) & (df["k60_rk_buy"].fillna(99) <= 2) & (df["t1_amt_yi"] >= 8)),
        ("K60_op2_rkB2_8", (df["k60_opzt"].fillna(0) >= 2) & (df["k60_rk_buy"].fillna(99) <= 2) & (df["t1_amt_yi"] >= 8)),
        ("K60_op1_rkB2_15", (df["k60_opzt"].fillna(0) >= 1) & (df["k60_rk_buy"].fillna(99) <= 2) & (df["t1_amt_yi"] >= 15)),
        ("K60_op2_rkB1_15", (df["k60_opzt"].fillna(0) >= 2) & (df["k60_rk_buy"].fillna(99) <= 1) & (df["t1_amt_yi"] >= 15)),
    ]
    sub_splits = [
        ("ALL", np.ones(len(df), dtype=bool)),
        ("YestZT_ALL", m_yzt),
        ("YestZT_10cm", m_yzt & m_10),
        ("YestZT_20cm", m_yzt & m_20),
        ("YestZT_10cm_gap05", m_yzt & m_10 & (df["open_ret"] >= 0.0) & (df["open_ret"] <= 0.06)),
        ("YestNonZT_ALL", m_nzt),
        ("YestNonZT_10cm", m_nzt & m_10),
        ("YestNonZT_20cm", m_nzt & m_20),
        ("YestNonZT_Act20", m_nzt & (df["t1_zt_cnt_20d"].fillna(0) >= 1)),
    ]

    rows = []
    for s_nm, s_m in sec_specs:
        for sp_nm, sp_m in sub_splits:
            m_comb = hyg & s_m & sp_m
            if int(m_comb.sum()) < 15:
                continue
            for ex_m in ("d2", "zt", "d5"):
                if sp_nm.startswith("YestNonZT") and ex_m == "zt":
                    continue
                rows.append(eval_variant(df, m_comb, f"{s_nm}__{sp_nm}", ex_m, cal, c300, s43_keys, s43_days))

    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "h4_all_variants_4epoch.csv", index=False)
    print(f"Evaluated {len(res)} H4 variants in {time.time()-t0:.1f}s")
    pos = res[res["pos4_top1"] & (res["top1_nav80"] > 1.0)].sort_values("slot_nav80", ascending=False)
    print(f"=== 4-EPOCH ALL-POSITIVE H4 VARIANTS (Top1 mean>0 in all 4 epochs): {len(pos)} / {len(res)} ===")
    if len(pos):
        cols = ["name", "exit", "top1_n", "top1_wr", "top1_mean80", "top1_nav80", "top1_ex3_nav80", "slot_nav80", "slot_ex3_nav80", "slot_mdd80", "ov_day_pct", "e21_24_m", "e25_m", "e26a_m", "e26b_m"]
        print(pos[cols].head(20).to_string(index=False))
    print("\n=== SUMMARY BY SPLIT (Best per split, ranked by top1_nav80) ===")
    for sp_nm, _ in sub_splits:
        sub_sp = res[res["name"].str.endswith("__" + sp_nm)].sort_values("top1_nav80", ascending=False)
        if not sub_sp.empty:
            r = sub_sp.iloc[0]
            print(f"  {sp_nm:18s} | best={r['name']:36s} ({r['exit']}) | n={r['top1_n']:3d} wr={r['top1_wr']:4.1f}% m80={r['top1_mean80']:+5.2f}% nav={r['top1_nav80']:6.2f}x ex3={r['top1_ex3_nav80']:6.2f}x | slot={r['slot_nav80']:6.2f}x | 4ep=[{r['e21_24_m']:+.2f}/{r['e25_m']:+.2f}/{r['e26a_m']:+.2f}/{r['e26b_m']:+.2f}]")


if __name__ == "__main__":
    main()
