#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step0c_backfill_eligible_gaps.py
Backfill missing/zero-volume 5m bars via Baostock (adjustflag='3') for:
  1) All remaining eligible non-taken candidates in 1to2, 20cm (incl. 300270 zero-vol), 4to5, 2to3, 3to4, high
  2) All Union22 Fangong Top-3 legs [buy_date .. buy_date+6]
Appends to _cache/baostock_5m_v231_backfill.parquet without duplicating existing volume-valid rows.
Zero yfinance (D12).
"""
from __future__ import annotations

import os
import pickle
import sys
import time
from pathlib import Path

import baostock as bs
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
BF_PATH = CACHE_DIR / "baostock_5m_v231_backfill.parquet"

sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(SIM / "backtests_astock/rd_500vec_20261203/e3_20cm_500vec"))
sys.path.insert(0, str(SIM / "backtests_astock/rd_human_opt_20261203/e3_human_consensus"))
sys.path.insert(0, str(SIM / "backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly"))

import e3v3_loader
import step0_audit_baseline_and_coverage as s0a
import _v22_engine as v22

e3v3_loader.CACHE_DIR = SIM / "backtests_astock/rd_human_opt_20261203/e3_human_consensus/_cache"


def main() -> None:
    t0 = time.time()
    d_full = e3v3_loader.load_e3v3_data(start_slice="2019-05-01", end_cutoff="2026-12-01", use_cache=True)
    rd38 = pickle.load(open(SIM / "backtests_astock2/rd038_grand_bundle_assembly_20261126/_cache/rd038_master_cache.pkl", "rb"))
    feat = pickle.load(open(SIM / "backtests_astock/rd_v231_theme_upgrade_20261203/_cache/pit_features_full.pkl", "rb"))
    raw45 = pickle.load(open(SIM / "backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly/_cache/v22_dirb_ledgers_full.pkl", "rb"))["ledgers"]["SJ114_7f_DtDefer"]["raw"]
    w2 = pd.read_parquet(SIM / "backtests_astock/v22_fangong_scorecard_20261201/data/w2_winner_scores.parquet")

    reg = pd.read_parquet(f"{v22.RD049}/_cache/rd049_daily_regime_pit.parquet")
    reg_idx = v22.cm49.build_2d_states(reg, y_cut=42.0, x_sh=20.0, x_dp=42.0).set_index("trade_date")
    dirA_raw = pd.read_parquet(f"{v22.P1A}/dirA_pass_Risk7D2_Tight80_raw.parquet")
    c_v22 = v22.apply_v22_modifications(rd38, reg_idx, use_p2=True, use_dirA=True, dirA_raw_df=dirA_raw)

    dates = [str(x)[:10] for x in d_full["dates"]]
    d2i = d_full["d2i"]
    c2j = d_full["c2j"]

    needed_pairs: set[tuple[str, str]] = set()
    # 1. All eligible passing rows across 3to4, 2to3, 1to2
    for st, vkey, thr_v in [("3to4", "m4_4way_bl15", 90.0), ("2to3", "m2_pair_cold45_d15", 90.0), ("1to2", None, 295.0)]:
        df = c_v22["pools_ext"][st]
        if vkey:
            vc = c_v22["other5_variants"][st][vkey]
            sc, mk = vc["score"], vc["mask"]
        else:
            sc, mk = df["orig_score"].to_numpy(float), None
        elig = df["can_buy_hygiene"].fillna(True).to_numpy(bool) & np.isfinite(sc) & (sc >= thr_v) & (mk if mk is not None else True)
        sub = df[elig & df["buy_date"].between("2021-11-16", "2026-11-16")]
        for r in sub.itertuples(index=False):
            c6 = str(r.code).zfill(6); bd = str(r.buy_date)[:10]; ed = str(r.exit_date)[:10]
            if bd in d2i and ed in d2i:
                for k in range(d2i[bd], min(len(dates), d2i[ed] + 2)):
                    needed_pairs.add((c6, dates[k]))

    # 2. 20cm & high
    for st in ("20cm", "high"):
        df = rd38["pools_ext"][st].copy(); df["c6"] = df["code"].astype(str).str.zfill(6)
        if st == "20cm":
            m_df = df[["buy_date", "c6"]].merge(feat["20cm"][["buy_date", "c6", "delta_thm"]].drop_duplicates(["buy_date", "c6"]), on=["buy_date", "c6"], how="left")
            sc_b = np.where(df["buy_date"] < "2023-01-03", df["orig_score"], rd38["sc20_aligned"]["stack_c50_avg"])
            thr = np.where(df["buy_date"] < "2023-01-03", 82.0, 80.0)
            sub = df[df["can_buy_hygiene"].fillna(True) & ((sc_b + m_df["delta_thm"].fillna(0.0).to_numpy(float)) >= thr)]
        else:
            m_df = df[["buy_date", "c6"]].merge(feat["high"][["buy_date", "c6", "dual_mine_ok", "score_v231"]].drop_duplicates(["buy_date", "c6"]), on=["buy_date", "c6"], how="left")
            sub = df[df["can_buy_hygiene"].fillna(True) & m_df["dual_mine_ok"].fillna(True) & (m_df["score_v231"].fillna(df["orig_score"]) >= 88.0)]
        for r in sub[sub["buy_date"].between("2021-11-16", "2026-11-16")].itertuples(index=False):
            c6 = str(r.code).zfill(6); bd = str(r.buy_date)[:10]; ed = str(r.exit_date)[:10]
            if bd in d2i and ed in d2i:
                for k in range(d2i[bd], min(len(dates), d2i[ed] + 2)):
                    needed_pairs.add((c6, dates[k]))

    # 3. 4to5 raw45
    for r in raw45.itertuples(index=False):
        c6 = str(r.code).zfill(6); bd = str(r.buy_date)[:10]; ed = str(r.exit_date)[:10]
        if bd in d2i and ed in d2i:
            for k in range(d2i[bd], min(len(dates), d2i[ed] + 2)):
                needed_pairs.add((c6, dates[k]))

    # 4. Fangong Union22 Top-3 legs
    u22 = w2[(~w2["is_live_holdout"]) & (w2["p_gate"] == 0) & (w2["in_union22"])].copy()
    u22["t0_date"] = u22["t0_date"].astype(str).str[:10]
    u22["buy_date"] = u22["buy_date"].astype(str).str[:10]
    u22["c6"] = u22["code6"].astype(str).str.zfill(6)
    u22 = u22[u22["buy_date"] <= "2026-11-16"].drop_duplicates(["t0_date", "c6"]).copy()
    f_sub = feat["fangong"][feat["fangong"]["in_union22"]][["t0_date", "c6", "delta_thm"]].drop_duplicates(["t0_date", "c6"])
    u22 = u22.merge(f_sub, on=["t0_date", "c6"], how="left")
    u22["rk_score"] = u22["M4_PureTape_Integer"].astype(float) + u22["delta_thm"].fillna(0.0)
    for t0_d in sorted(u22["t0_date"].unique()):
        g = u22[u22["t0_date"] == t0_d].copy()
        bdt = str(g["buy_date"].iloc[0])
        if bdt not in d2i:
            continue
        i1 = d2i[bdt]
        g["j"] = g["c6"].map(c2j); g = g[g["j"].notna()].copy()
        if g.empty:
            continue
        jj = g["j"].astype(int).to_numpy()
        ao1, pac1 = d_full["adj_open"][i1, jj], d_full["prev_adj_c"][i1, jj]
        ah1, al1 = d_full["adj_high"][i1, jj], d_full["adj_low"][i1, jj]
        op_r = ao1 / pac1 - 1.0
        lim = np.where(d_full["is_30_mat"][0, jj], 0.30, np.where(d_full["is_20_mat"][i1, jj], 0.20, np.where(d_full["is_st"][i1, jj], 0.05, 0.10)))
        one_zt = (np.abs(ah1 - al1) <= np.maximum(ah1 * 1e-4, 1e-4)) & (op_r >= lim - 0.003)
        ok = d_full["has_trade"][i1, jj] & (~d_full["is_st"][i1, jj]) & (~one_zt) & np.isfinite(op_r) & (op_r < lim - 0.003) & (op_r >= -0.08) & (op_r <= 0.08) & (ao1 > 0)
        for r in g[ok].sort_values(["rk_score", "ticker"], ascending=[False, True], kind="mergesort").head(3).itertuples(index=False):
            for tk in range(i1, min(i1 + 7, len(dates))):
                needed_pairs.add((str(r.c6), dates[tk]))

    all_codes = {c for c, _ in needed_pairs}
    raw_open_map, _ = s0a.build_raw_open_and_daily(d_full, all_codes)
    idx = s0a.load_intraday_indexes(all_codes, raw_open_map)
    b5m = idx["b5m_full"]

    # Check missing OR zero-volume (where stock actually traded on daily!)
    missing = []
    for c6, dt in sorted(needed_pairs):
        if (c6, dt) not in raw_open_map:
            continue  # suspended / non-trading day
        arr = b5m.get((c6, dt))
        if arr is None or float(np.sum(arr[:, 5])) <= 0.0:
            missing.append((c6, dt))

    print(f"[Step 0c] Total needed trading pairs={len(needed_pairs)} | Missing or zero-vol={len(missing)}", flush=True)
    if not missing:
        return

    # Group contiguous spans by code to minimize baostock queries
    by_code: dict[str, list[str]] = {}
    for c6, dt in missing:
        by_code.setdefault(c6, []).append(dt)

    bs.login()
    new_frames = []
    no_data = 0
    for c6, dts in sorted(by_code.items()):
        code_bs = ("sh." if c6.startswith(("6", "5")) else "sz.") + c6
        sd, ed = min(dts), max(dts)
        rs = bs.query_history_k_data_plus(
            code_bs, "date,time,open,high,low,close,volume,amount",
            start_date=sd, end_date=ed, frequency="5", adjustflag="3",
        )
        rows = []
        while rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
        if not rows:
            no_data += 1
            continue
        df_b = pd.DataFrame(rows, columns=["date", "time", "open", "high", "low", "close", "volume", "amount"])
        df_b = df_b[df_b["date"].isin(set(dts))].copy()
        if df_b.empty:
            continue
        df_b["c6"] = c6
        df_b["hhmm_int"] = df_b["time"].astype(str).str[8:12].astype(int)
        for col in ("open", "high", "low", "close", "volume", "amount"):
            df_b[col] = pd.to_numeric(df_b[col], errors="coerce").fillna(0.0)
        new_frames.append(df_b[["c6", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"]])
    bs.logout()

    if new_frames:
        add_df = pd.concat(new_frames, ignore_index=True)
        if BF_PATH.exists():
            old_df = pd.read_parquet(BF_PATH)
            comb = pd.concat([old_df, add_df], ignore_index=True)
        else:
            comb = add_df
        comb.drop_duplicates(["c6", "date", "hhmm_int"], keep="last", inplace=True)
        comb.sort_values(["c6", "date", "hhmm_int"], inplace=True)
        comb.to_parquet(BF_PATH, index=False)
        print(f"  Appended {len(add_df)} bars ({len(by_code)} codes, no_data={no_data}) -> total backfill rows={len(comb)} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
