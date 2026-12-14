#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""01_diag_duli20cm.py — Extract 2021-2026 strict-PIT s_duli_20cm pool (with A1..A4) & dissect 2025 loss vs 2026H2 win."""
from __future__ import annotations

import inspect, json, math, os, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

TRACK3 = Path(__file__).resolve().parent.parent
if str(TRACK3) not in sys.path:
    sys.path.insert(0, str(TRACK3))
import _lib_core as lc  # noqa: E402
import _lib_eval as le  # noqa: E402
sys.path.insert(0, str(lc.SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"))
import dual_core_temp_radar as dctr  # noqa: E402
import step1c_extract_duli20cm as ex20  # noqa: E402

OUT_DIR = TRACK3 / "duli20cm"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_lhb_1d_5y(asof_date: str) -> dict[tuple[str, str], tuple[float, int]]:
    cols = ["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "NET", "EXPLANATION", "TRADE_ID"]
    flt = (ds.field("TRADE_DATE") >= "2021-01-01") & (ds.field("TRADE_DATE") <= f"{asof_date} 99")
    frames = []
    for p in (dctr.LHB_BUY_PQ, dctr.LHB_SELL_PQ):
        if p.exists():
            t = ds.dataset(p, format="parquet").scanner(columns=cols, filter=flt).to_table()
            if t.num_rows > 0:
                frames.append(t.to_pandas())
    lhb = pd.concat(frames, ignore_index=True)
    lhb["date_str"] = lhb["TRADE_DATE"].astype(str).str[:10]
    lhb = lhb[lhb["date_str"] <= asof_date].copy()
    lhb["code6"] = lhb["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)
    lhb["dept_name"] = lhb["OPERATEDEPT_NAME"].astype(str).str.strip()
    lhb["exp_str"] = lhb["EXPLANATION"].astype(str)
    lhb = lhb[~lhb["dept_name"].isin(dctr.CAT_NAMES) & (~lhb["exp_str"].str.contains("严重异常期间", na=False))].copy()
    for c in ("BUY", "SELL", "NET"):
        lhb[c] = pd.to_numeric(lhb[c], errors="coerce").fillna(0.0)
    lhb = lhb.drop_duplicates(subset=["date_str", "code6", "TRADE_ID", "dept_name", "BUY", "SELL"])
    sub_1d = lhb[~lhb["exp_str"].str.contains("连续|三个交易日|3个交易日", na=False)].copy()
    is_inst = sub_1d["dept_name"].str.contains(dctr.RE_INST, na=False).to_numpy(bool)
    nv = sub_1d["NET"].to_numpy(float)
    sub_1d["inst_net_yi"] = np.where(is_inst, nv, 0.0) / 1e8
    sub_1d["inst_neg_cnt"] = (is_inst & (nv < 0)).astype(np.int32)
    per_tid = sub_1d.groupby(["date_str", "code6", "TRADE_ID"], as_index=False).agg(inst_net=("inst_net_yi", "sum"), n_inst_neg=("inst_neg_cnt", "sum"))
    best = per_tid.sort_values(["date_str", "code6", "inst_net", "TRADE_ID"], ascending=[True, True, False, True]).groupby(["date_str", "code6"], as_index=False).first()
    return {(r.date_str, r.code6): (float(r.inst_net), int(r.n_inst_neg)) for r in best.itertuples(index=False)}


def load_table2_5y(idx_maps: dict) -> tuple[pd.DataFrame, list[str]]:
    df_t2 = pd.read_parquet(dctr.TABLE2_PARQ)
    df_t2["trade_date"] = df_t2["trade_date"].astype(str).str[:10]
    t2_cal = sorted(df_t2["trade_date"].unique().tolist())
    return df_t2, t2_cal


def main() -> None:
    t0 = time.time()
    ctx = lc.c26.load_market_context()
    cal, c3_ret, idx_maps = ctx["cal"], ctx["c3_ret"], ctx["idx_maps"]
    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
        "ret", "open_ret", "amt_yi", "turn_pct", "float_mv_yi", "real_free_mcap_yi",
        "ret_5d", "ret_20d", "dist_ma5", "dist_ma20", "amt_20d_mean",
        "is_zt", "is_yizi", "is_dt", "streak", "zt_cnt_20d", "first_seal_hhmm", "reopen_cnt",
        "lhb_inst_net_yi", "lhb_inst_net_1d_yi", "lhb_youzi_net_yi", "lhb_lasa_buy_pct",
        "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d",
    ]
    sfc = pq.read_table(lc.SFC_PQ, columns=cols, filters=[("mkt", "in", ["SH10", "SZ10", "20cm"]), ("date", ">=", "2021-01-01")]).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last").reset_index(drop=True)

    # Market 20cm temperature stats (T-1)
    s20 = sfc[sfc["mkt"] == "20cm"]
    m20 = s20.groupby("date").agg(
        zt20_cnt=("is_zt", "sum"),
        avg20_ret=("ret", "mean"),
        amt20_sum=("amt_yi", "sum"),
    ).sort_index()
    m20_t1 = m20.shift(1).add_prefix("t1_").reset_index()

    mb = pd.read_parquet(lc.BREADTH_PQ)
    mb["date"] = mb["date"].astype(str).str[:10]

    # Extract duli20cm across 2021-01-01..2026-12-12
    c20_codes = set(sfc.loc[(sfc["mkt"] == "20cm") & sfc["is_zt"].fillna(False), "code6"].unique())
    sub20 = sfc[sfc["code6"].isin(c20_codes)].copy()
    df_t2, t2_cal = load_table2_5y(idx_maps)
    lhb_1d = load_lhb_1d_5y("2026-12-12")
    src20 = inspect.getsource(ex20.extract_duli20cm_2026).replace('"2026-01-01"', '"2021-01-01"')
    ns20: dict[str, Any] = {"np": np, "pd": pd, "json": json, "math": math, "dctr": dctr, "_build_20cm_mtm": ex20._build_20cm_mtm}
    exec(src20, ns20)
    t20 = ns20["extract_duli20cm_2026"](sfc[sfc["mkt"].isin(["SH10", "SZ10", "20cm"])], "2026-12-12", lhb_1d, df_t2, t2_cal, "OK")
    t20 = t20[t20["is_settled"]].copy()
    t20["sig_date"] = t20["signal_date"].astype(str).str[:10]
    t20["buy_date"] = t20["buy_date"].astype(str).str[:10]
    t20["code6"] = t20["code6"].astype(str).str.zfill(6)
    t20["net_ret_080"] = t20["net_ret_080"].astype(float)
    t20["mtm_pairs_json"] = t20["mtm_pairs_080_json"]
    t20["score"] = t20["rank_score"].astype(float)
    t20["buy_hhmm"] = 925

    # Compute A1..A4 + zdjk PIT
    sp_map, _ = lc.c26.compute_abn_series_for_codes(sub20, cal, idx_maps)
    t20["sp10"] = [sp_map.get((r.sig_date, r.code6), (100.0, 200.0))[0] for r in t20.itertuples(index=False)]
    t20["sp30"] = [sp_map.get((r.sig_date, r.code6), (100.0, 200.0))[1] for r in t20.itertuples(index=False)]
    t20["zdjk_ext"] = [lc.is_zdjk_pit(r.sig_date, r.buy_date, r.code6) for r in t20.itertuples(index=False)]
    sig_sfc = sub20[["date", "code6", "dist_ma20", "dist_ma5", "ret_5d", "amt_20d_mean", "real_free_mcap_yi", "first_seal_hhmm", "reopen_cnt", "lhb_youzi_net_yi", "lhb_lasa_buy_pct", "reg_letter_10d", "tox_90d"]].rename(columns={"date": "sig_date"})
    t20 = t20.merge(sig_sfc, on=["sig_date", "code6"], how="left")
    t20["a14_ok"] = (~t20["zdjk_ext"]) & (t20["reg_letter_10d"].fillna(0) == 0) & (~t20["tox_90d"].fillna(False)) & (t20["sp10"] > 0.0) & (t20["sp30"] > 18.0)
    t20["t1_mkt_t"] = t20["sig_date"].map(ctx["mkt_t_map"])
    t20 = t20.merge(mb[["date", "t1_adv_pct", "t1_zt_cnt", "t1_dt_cnt", "t1_mkt_amt_ratio_20d"]], left_on="buy_date", right_on="date", how="left")
    t20 = t20.merge(m20_t1, left_on="buy_date", right_on="date", how="left", suffixes=("", "_m20"))

    cache_dir = OUT_DIR / "_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    t20.to_parquet(cache_dir / "duli20_5y_raw.parquet", index=False)

    # Diagnostics print
    clean = t20[t20["a14_ok"]].copy()
    print(f"Total extracted 2021-2026: {len(t20)} | A1..A4 clean: {len(clean)} | L6b ON & A1..A4: {int(clean['l6b_switch_on'].sum())}")
    for lbl, sub in [("All_L5_Clean", clean), ("L6b_ON_Clean", clean[clean["l6b_switch_on"]]), ("L6b_ON_GE17T", clean[clean["l6b_switch_on"] & (clean["t1_mkt_t"] >= 1.7)])]:
        print(f"\n--- {lbl} (n={len(sub)}) ---")
        for wnm, lo, hi in [("IS_21_23", "2021-01-01", "2023-12-31"), ("VAL_24", "2024-01-01", "2024-12-31"), ("P2_25", "2025-01-01", "2025-12-31"), ("26H1", "2026-01-01", "2026-06-30"), ("26H2", "2026-07-01", "2026-12-14")]:
            m1 = le.eval_window(sub, cal, c3_ret, lo, hi, n_slots=1)
            m2 = le.eval_window(sub, cal, c3_ret, lo, hi, n_slots=2)
            print(f"  {wnm:8s}: pool={m1['pool_n']:3d} wr={m1['wr%']:5.1f}% dew80={m1['dew_avg80%']:+5.2f}% | 1s_80={m1['nav_80x']:.3f}x 1s_120={m1['nav_120x']:.3f}x | 2s_80={m2['nav_80x']:.3f}x 2s_120={m2['nav_120x']:.3f}x mdd120={m2['mdd_120%']:.1f}%")

    # Feature dissection on 2025 vs 2026H2 (on clean L5 & L6b_ON & GE17T)
    print("\n=== FEATURE DISSECTION: 2025 vs 2026H1 vs 2026H2 (clean L5, n_25={}, n_26h2={}) ===".format(
        len(clean[(clean["buy_date"] >= "2025-01-01") & (clean["buy_date"] <= "2025-12-31")]),
        len(clean[clean["buy_date"] >= "2026-07-01"]),
    ))
    c25 = clean[(clean["buy_date"] >= "2025-01-01") & (clean["buy_date"] <= "2025-12-31")]
    c26h1 = clean[(clean["buy_date"] >= "2026-01-01") & (clean["buy_date"] <= "2026-06-30")]
    c26h2 = clean[clean["buy_date"] >= "2026-07-01"]
    checks = [
        ("n_inst_neg == 0", lambda d: d["n_inst_neg"].fillna(0) == 0),
        ("n_inst_neg >= 1", lambda d: d["n_inst_neg"].fillna(0) >= 1),
        ("dist_ma20 <= 0.35", lambda d: d["dist_ma20"].fillna(0) <= 0.35),
        ("dist_ma20 > 0.35", lambda d: d["dist_ma20"].fillna(0) > 0.35),
        ("entry_gap >= -2%", lambda d: d["entry_gap_pct"] >= -2.0),
        ("entry_gap < -2%", lambda d: d["entry_gap_pct"] < -2.0),
        ("entry_gap <= 8%", lambda d: d["entry_gap_pct"] <= 8.0),
        ("sc_6pt >= 4", lambda d: d["sc_6pt"] >= 4),
        ("sc_6pt >= 5", lambda d: d["sc_6pt"] >= 5),
        ("sc_6pt == 6", lambda d: d["sc_6pt"] == 6),
        ("t1_mkt_t >= 1.7", lambda d: d["t1_mkt_t"] >= 1.7),
        ("t1_zt20_cnt >= 10", lambda d: d["t1_zt20_cnt"].fillna(0) >= 10),
        ("t1_avg20_ret >= 0", lambda d: d["t1_avg20_ret"].fillna(0) >= 0),
        ("t1_adv_pct >= 50", lambda d: d["t1_adv_pct"].fillna(0) >= 50),
        ("amt_yi >= 10", lambda d: d["amt_yi"] >= 10.0),
        ("code 300/301", lambda d: d["code6"].str.startswith("30")),
        ("code 688/689", lambda d: d["code6"].str.startswith("68")),
    ]
    for fnm, fn in checks:
        parts = []
        for pnm, dfp in [("25", c25), ("26H1", c26h1), ("26H2", c26h2)]:
            s = dfp[fn(dfp)]
            parts.append(f"{pnm}:n={len(s):3d},wr={(s['net_ret_080']>0).mean()*100 if len(s) else 0:4.0f}%,avg={s['net_ret_080'].mean()*100 if len(s) else 0:+5.2f}%")
        print(f"  {fnm:20s} | " + " | ".join(parts))
    print(f"[01_diag_duli20cm DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
