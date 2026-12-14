#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""07_test_buwen_ebb_tide_hypothesis.py — Neutral 5Y & 25-26 PIT test of Buwen's #55 ebb-tide hypothesis on Subaccounts A, B, C."""
from __future__ import annotations

import os, sys, time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
TRANS_DIR = SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/transient_26h2"
RP_DIR = SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/regime_prio"
RD1_W3 = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration"

for _p in (TRANS_DIR, RP_DIR, RD1_W3):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _common_26h2 as c26  # noqa: E402
import _w3_sub_and_exits as w3s  # noqa: E402
import _jw_assembler as jwa  # noqa: E402


def norm_ledger(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    if "sig_date" not in d.columns and "signal_date" in d.columns:
        d["sig_date"] = d["signal_date"]
    d["buy_date"] = d["buy_date"].astype(str).str[:10]
    d["sig_date"] = d["sig_date"].astype(str).str[:10]
    d["exit_date"] = d["exit_date"].astype(str).str[:10]
    d["code6"] = d["code6"].astype(str).str.zfill(6)
    if "net_ret_080" not in d.columns:
        d["net_ret_080"] = d["net_ret"].astype(float)
    d["net_ret_080"] = d["net_ret_080"].astype(float)
    if "gross_ret" not in d.columns or d["gross_ret"].isna().any():
        calc_gr = (1.0 + d["net_ret_080"]) / 0.992 - 1.0
        d["gross_ret"] = d["gross_ret"].fillna(calc_gr) if "gross_ret" in d.columns else calc_gr
    if "buy_hhmm" not in d.columns:
        d["buy_hhmm"] = 925
    if "exit_hhmm" not in d.columns:
        d["exit_hhmm"] = 1500
    if "score" not in d.columns:
        d["score"] = 0.0
    return d


def main() -> None:
    t0 = time.time()
    ctx = c26.load_market_context()
    cal, c3_ret = ctx["cal"], ctx["c3_ret"]
    base = jwa.load_joint_base()
    zdjk_fn = base["zdjk_fn"]
    mb = pd.read_parquet(c26.BREADTH_PQ)
    mb["date"] = mb["date"].astype(str).str[:10]
    mb["next_date"] = mb["date"].shift(-1)
    mb["t0_adv_pct"] = mb["adv_pct"]
    mb["t1_dt_cnt"] = mb["t1_dt_cnt"].fillna(0)

    sfc_m = pq.read_table(c26.SFC_PQ, columns=["date", "amt_yi"], filters=[("date", ">=", "2021-01-01")]).to_pandas()
    sfc_m["date"] = sfc_m["date"].astype(str).str[:10]
    mkt_t_s = sfc_m.groupby("date")["amt_yi"].sum().div(10000.0).sort_index()
    t1_amt_map = mkt_t_s.shift(1).to_dict()

    # Load ledgers
    abn_raw = norm_ledger(pd.read_parquet(TRANS_DIR / "abn12_purify_trades.parquet"))
    abn_raw["zdjk_ext"] = [zdjk_fn(r.sig_date, r.buy_date, r.code6) for r in abn_raw.itertuples(index=False)]
    a1 = norm_ledger(abn_raw[abn_raw["ds_zt"].between(1, 2) & abn_raw["open_ret"].between(-0.035 - 1e-9, 0.035 + 1e-9) & (~abn_raw["zdjk_ext"])].copy())

    cand = pd.read_parquet(RD1_W3 / "final_candidates_ledger.parquet")
    c3_raw = norm_ledger(cand[cand["pattern_id"] == "C3_FamC_AbnCtrl_Wave2_T3C"].copy())
    c3_raw["zdjk_ext"] = [zdjk_fn(r.sig_date, r.buy_date, r.code6) for r in c3_raw.itertuples(index=False)]
    a2_a14 = norm_ledger(c3_raw[c3_raw["a14_pass"] & (~c3_raw["zdjk_ext"])].copy())
    a2_full = norm_ledger(c3_raw[~c3_raw["zdjk_ext"]].copy())

    t0_all = pd.read_parquet(RP_DIR / "tier0_full_25_26_pit.parquet")
    b20 = norm_ledger(t0_all[(t0_all["strategy"] == "s_duli_20cm") & (t0_all["amt_t1_T"] >= 1.7)].copy())

    c4b = norm_ledger(pd.read_parquet(TRANS_DIR / "duli4b_trades.parquet"))
    c4b["zdjk_ext"] = [zdjk_fn(r.sig_date, r.buy_date, r.code6) for r in c4b.itertuples(index=False)]
    c4b = c4b[~c4b["zdjk_ext"]].copy()

    # Evaluate each across breadth buckets (E25_26 and 5Y where applicable)
    for nm, df, min_dt in [
        ("A1_S4Pure_b35", a1, "2025-01-01"),
        ("A2_C3_A14", a2_a14, "2025-01-01"),
        ("A2_C3_Full", a2_full, "2025-01-01"),
        ("A_Combo_A14", pd.concat([a1, a2_a14], ignore_index=True), "2025-01-01"),
        ("B_duli20cm_ge17T_26H2", b20, "2026-07-01"),
        ("C_duli4b_ALL_25_26", c4b, "2025-01-01"),
        ("C_duli4b_ALL_5Y", c4b, "2021-01-01"),
    ]:
        d = df[df["buy_date"] >= min_dt].merge(mb[["date", "t1_adv_pct", "t1_dt_cnt", "t1_zt_cnt", "t0_adv_pct", "t1_mkt_amt_ratio_20d"]], left_on="buy_date", right_on="date", how="left")
        d["t1_amt"] = d["buy_date"].map(t1_amt_map)
        if "t1_mkt_t" in d.columns:
            d["t1_amt"] = d["t1_amt"].fillna(d["t1_mkt_t"])
        elif "amt_t1_T" in d.columns:
            d["t1_amt"] = d["t1_amt"].fillna(d["amt_t1_T"])
        print(f"\n=== BUWEN #55 EBB-TIDE SPLIT: {nm} (n={len(d)}) ===")
        splits = [
            ("ALL", pd.Series(True, index=d.index)),
            ("Ebb_t1_adv<35%", d["t1_adv_pct"] < 35.0),
            ("Weak_t1_adv<45%", d["t1_adv_pct"] < 45.0),
            ("NonBull_t1_adv<55%", d["t1_adv_pct"] < 55.0),
            ("Bull_t1_adv>=50%", d["t1_adv_pct"] >= 50.0),
            ("Ice_dt_cnt>=20", d["t1_dt_cnt"] >= 20),
            ("ModVol_1.3_1.85T", d["t1_amt"].between(1.30, 1.85)),
            ("HiVol_>=1.85T", d["t1_amt"] >= 1.85),
        ]
        for sname, m in splits:
            s = d[m]
            if s.empty:
                print(f"  {sname:20s}: n= 0")
                continue
            r = s["net_ret_080"]
            dew = s.groupby("buy_date")["net_ret_080"].mean().mean() * 100.0
            print(f"  {sname:20s}: n={len(s):2d} wr={(r>0).mean()*100:5.1f}% avg={r.mean()*100:+6.2f}% dew={dew:+6.2f}% med={r.median()*100:+6.2f}% min={r.min()*100:+6.2f}%")

    # Also check: in C_duli4b (2025-2026), when holding through a market rebound day (t0_adv_pct >= 65%), does it dump or win?
    d4_reb = c4b[c4b["buy_date"] >= "2025-01-01"].merge(mb[["date", "t1_adv_pct", "t0_adv_pct"]], left_on="buy_date", right_on="date", how="left")
    d4_reb["t1_amt"] = d4_reb["buy_date"].map(t1_amt_map).fillna(d4_reb["t1_mkt_t"])
    print("\n=== C_duli4b 2025-2026: t1_adv<45% split by buy-day breadth (rebound vs continued weak) ===")
    weak_t1 = d4_reb[d4_reb["t1_adv_pct"] < 45.0]
    for lbl, m in [
        ("t0_adv<35% (still weak)", weak_t1["t0_adv_pct"] < 35.0),
        ("t0_adv 35-65%", weak_t1["t0_adv_pct"].between(35.0, 65.0)),
        ("t0_adv>=65% (rebound)", weak_t1["t0_adv_pct"] >= 65.0),
    ]:
        s = weak_t1[m]
        print(f"  {lbl:25s}: n={len(s):2d} wr={(s['net_ret_080']>0).mean()*100 if len(s) else 0:5.1f}% avg={s['net_ret_080'].mean()*100 if len(s) else 0:+6.2f}%")

    print(f"\n[07_test_buwen_ebb_tide_hypothesis DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
