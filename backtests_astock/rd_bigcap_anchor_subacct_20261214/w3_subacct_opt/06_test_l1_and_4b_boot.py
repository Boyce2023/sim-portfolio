#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""06_test_l1_and_4b_boot.py — Test L1 32-industry resonance on Subaccts A/B and 200x random sort on Subacct C."""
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

    # 1. Subaccount C 200x random sort on [1.30, 1.85T] & rat<=1.15
    c4b = norm_ledger(pd.read_parquet(TRANS_DIR / "duli4b_trades.parquet"))
    d4b_25 = pd.read_csv(RP_DIR / "step4_duli4b_25_26_trades.csv")
    d4b_25["buy_date"] = d4b_25["buy_date"].astype(str).str[:10]
    d4b_25["code6"] = d4b_25["code6"].astype(str).str.zfill(6)
    c4b = c4b.merge(d4b_25[["buy_date", "code6", "amt_T", "a14_ok"]], on=["buy_date", "code6"], how="left")
    c4b["zdjk_ext"] = [zdjk_fn(r.sig_date, r.buy_date, r.code6) for r in c4b.itertuples(index=False)]
    sfc_m = pq.read_table(c26.SFC_PQ, columns=["date", "amt_yi"], filters=[("date", ">=", "2021-01-01")]).to_pandas()
    sfc_m["date"] = sfc_m["date"].astype(str).str[:10]
    mkt_reg = sfc_m.groupby("date")["amt_yi"].sum().div(10000.0).shift(1).rename("t1_mkt_amt_T").reset_index()
    c4_e = c4b[~c4b["zdjk_ext"]].merge(mkt_reg, left_on="buy_date", right_on="date", how="left").merge(mb, left_on="buy_date", right_on="date", how="left", suffixes=("", "_mb"))
    c4_e["t1_amt"] = c4_e["t1_mkt_amt_T"].fillna(c4_e["t1_mkt_t"])
    c4_opt = c4_e[(c4_e["buy_date"] >= "2025-01-01") & c4_e["t1_amt"].between(1.30, 1.85) & (c4_e["t1_mkt_amt_ratio_20d"].fillna(1.0) <= 1.15)].copy()

    cal_2526 = [d for d in cal if "2025-01-01" <= d <= "2026-12-14"]
    rng = np.random.default_rng(42)
    nav80s, nav120s = [], []
    for _ in range(200):
        c4_opt["_rnd"] = rng.random(len(c4_opt))
        p = w3s.pick_nslot_fifo(c4_opt, n_slots=1, lock_same_stock=True, sort_cols=["buy_date", "buy_hhmm", "_rnd", "code6"], asc=[True, True, True, True])
        n80, _, _ = w3s._daily_mtm_nav_mdd(p, cal_2526, 1, 80.0)
        n120, _, _ = w3s._daily_mtm_nav_mdd(p, cal_2526, 1, 120.0)
        nav80s.append(n80)
        nav120s.append(n120)
    print("=== SUBACCOUNT C (1.30-1.85T & rat<=1.15, E25_26) 200x RANDOM SORT ===")
    print(f"  80bps:  p10={np.percentile(nav80s,10):.4f} p50={np.percentile(nav80s,50):.4f} p90={np.percentile(nav80s,90):.4f} win={(np.array(nav80s)>1).mean()*100:.1f}%")
    print(f"  120bps: p10={np.percentile(nav120s,10):.4f} p50={np.percentile(nav120s,50):.4f} p90={np.percentile(nav120s,90):.4f} win={(np.array(nav120s)>1).mean()*100:.1f}%")

    # 2. Check L1 32-industry resonance on s_duli_20cm (2025-2026 >=1.7T)
    t0_all = pd.read_parquet(RP_DIR / "tier0_full_25_26_pit.parquet")
    b20 = norm_ledger(t0_all[t0_all["strategy"] == "s_duli_20cm"].copy())
    b20_ge17 = b20[b20["amt_t1_T"] >= 1.7].copy()

    ml = pq.read_table(
        SIM / "data/mainline_master/all_a_mainline_pit_5y.parquet",
        columns=["as_of_date", "code6", "l1_id", "l1_name", "rank_in_l1", "pct_rank_in_l1", "core_tier", "total_score"],
        filters=[("code6", "in", sorted(b20_ge17["code6"].unique()))],
    ).to_pandas()
    ml["as_of_date"] = ml["as_of_date"].astype(str).str[:10]
    ml["code6"] = ml["code6"].astype(str).str.zfill(6)
    ml = ml.sort_values(["code6", "as_of_date"]).drop_duplicates(["code6", "as_of_date"], keep="last")

    # Join latest as_of_date <= sig_date (periodic snapshots!)
    b20_ml = []
    ml_by_c = {c: g for c, g in ml.groupby("code6", sort=False)}
    for r in b20_ge17.itertuples(index=False):
        g = ml_by_c.get(r.code6)
        if g is not None:
            g2 = g[g["as_of_date"] <= r.sig_date]
            if not g2.empty:
                last = g2.iloc[-1]
                b20_ml.append({"buy_date": r.buy_date, "code6": r.code6, "ml_l1": last["l1_id"], "ml_core_tier": last["core_tier"], "ml_rk_l1": last["rank_in_l1"], "ml_score": last["total_score"]})
    b20_j = b20_ge17.merge(pd.DataFrame(b20_ml), on=["buy_date", "code6"], how="left")

    wr_reg = pq.read_table(
        SIM / "data/mainline_master/mainline_wave_regime_pit.parquet",
        columns=["as_of_date", "level", "l1_id", "rank_in_market", "regime_tag", "ex_ret_1m"],
        filters=[("level", "=", "L1")],
    ).to_pandas()
    wr_reg["as_of_date"] = wr_reg["as_of_date"].astype(str).str[:10]
    wr_dates = sorted(wr_reg["as_of_date"].unique())
    l1_rk_map = {(r.as_of_date, r.l1_id): (r.rank_in_market, r.regime_tag, r.ex_ret_1m) for r in wr_reg.itertuples(index=False)}
    rk_list, tag_list = [], []
    for r in b20_j.itertuples(index=False):
        ds = [d for d in wr_dates if d <= r.sig_date]
        if ds and pd.notna(r.ml_l1):
            v = l1_rk_map.get((ds[-1], r.ml_l1))
            rk_list.append(v[0] if v else np.nan)
            tag_list.append(v[1] if v else None)
        else:
            rk_list.append(np.nan)
            tag_list.append(None)
    b20_j["l1_mkt_rk"] = rk_list
    b20_j["l1_regime"] = tag_list

    print("\n=== SUBACCOUNT B: L1 32-INDUSTRY RESONANCE CHECK (26H1 vs 26H2) ===")
    for pnm, lo, hi in [("26H1", "2026-01-01", "2026-06-30"), ("26H2", "2026-07-01", "2026-12-14")]:
        sub = b20_j[(b20_j["buy_date"] >= lo) & (b20_j["buy_date"] <= hi)]
        print(f"--- {pnm} (n={len(sub)}, cov={sub['l1_mkt_rk'].notna().sum()}) ---")
        for lbl, m in [
            ("ALL", pd.Series(True, index=sub.index)),
            ("L1_Top10", sub["l1_mkt_rk"].fillna(99) <= 10),
            ("L1_Top15", sub["l1_mkt_rk"].fillna(99) <= 15),
            ("L1_gt15_or_na", sub["l1_mkt_rk"].fillna(99) > 15),
            ("ML_T1_T2", sub["ml_core_tier"].astype(str).str.startswith(("T1", "T2"))),
        ]:
            s = sub[m]
            print(f"  {lbl:15s}: n={len(s):2d} wr={(s['net_ret_080']>0).mean()*100 if len(s) else 0:5.1f}% avg={s['net_ret_080'].mean()*100 if len(s) else 0:+5.2f}%")

    print(f"\n[06_test_l1_and_4b_boot DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
