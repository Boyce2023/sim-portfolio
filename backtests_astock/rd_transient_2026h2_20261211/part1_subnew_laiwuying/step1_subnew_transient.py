#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_subnew_transient.py — Track 1 Subnew 2026H2/S09/S10/S11 multi-window transient audit."""
from __future__ import annotations

import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _subnew_data_and_exits as sd  # noqa: E402
import _subnew_rules as sr  # noqa: E402
import _transient_eval_lib as te  # noqa: E402

EXITS_5M = ["N1O", "N1_1030", "N1C", "N2C", "N3C", "MA5", "N1Cut_Else_N2C", "ZT_Ride_Else_N1Cut"]
EXITS_DAILY = ["N1O", "N1C", "N2C", "N3C", "MA5", "N1Cut_Else_N2C", "ZT_Ride_Else_N1Cut"]


def build_pools(sub_df: pd.DataFrame) -> list[tuple[str, pd.DataFrame, bool]]:
    d1 = sub_df[(sub_df["listed_days"] == 1) & (sub_df["date"] >= "2023-04-10")]
    d2_5 = sub_df[(sub_df["listed_days"].between(2, 5)) & (sub_df["date"] >= "2023-04-10")]
    d6_30 = sub_df[sub_df["listed_days"].between(6, 30)]
    d6_60 = sub_df[sub_df["listed_days"].between(6, 60)]
    shr_m = lambda d: (d["t1_amt"] >= 5.0) & (d["t1_dd20"] <= -0.15) & (d["t1_amt_r20"] <= 0.85)
    amt5_m = lambda d: d["t1_amt"] >= 5.0
    m20 = lambda d: d["mkt"] == "20cm"
    m10 = lambda d: d["mkt"].isin(["SH10", "SZ10"])
    return [
        ("A1a_ALL", d1, False),
        ("A1a_20cm", d1[m20(d1)], False),
        ("A1a_10cm", d1[m10(d1)], False),
        ("A1b_ALL", d2_5, False),
        ("A1b_20cm", d2_5[m20(d2_5)], False),
        ("A1b_10cm", d2_5[m10(d2_5)], False),
        ("A1b_Shr_DD15", d2_5[amt5_m(d2_5) & (d2_5["t1_dd20"] <= -0.15) & (d2_5["t1_shrink_pk"] <= 0.70)], False),
        ("A2_d6_30_Shr_ALL", d6_30[shr_m(d6_30)], True),
        ("A2_d6_30_Shr_20cm", d6_30[shr_m(d6_30) & m20(d6_30)], True),
        ("A2_d6_30_Shr_10cm", d6_30[shr_m(d6_30) & m10(d6_30)], True),
        ("A2_d6_30_Amt5_20cm", d6_30[amt5_m(d6_30) & m20(d6_30)], True),
        ("A2_d6_30_All_20cm", d6_30[m20(d6_30)], True),
        ("A2_d6_30_All_10cm", d6_30[m10(d6_30)], True),
        ("A2_d6_60_Shr_ALL", d6_60[shr_m(d6_60)], True),
        ("A2_d6_60_Shr_20cm", d6_60[shr_m(d6_60) & m20(d6_60)], True),
        ("A2_d6_60_Shr_10cm", d6_60[shr_m(d6_60) & m10(d6_60)], True),
        ("A2_d6_60_Amt5_20cm", d6_60[amt5_m(d6_60) & m20(d6_60)], True),
    ]


def eval_b0_0925(df: pd.DataFrame, daily_idx: dict[str, dict[str, Any]], bars_map: dict, is_lim: bool, exits: list[str], require_5m: bool) -> tuple[dict[str, pd.DataFrame], int, int]:
    by_ex: dict[str, list[dict[str, Any]]] = defaultdict(list)
    n_sig, n_miss = 0, 0
    for r in df.itertuples(index=False):
        if require_5m and not bool(r.has_5m):
            continue
        dt_s, c6_s = str(r.date), str(r.code6)
        dc = daily_idx.get(c6_s)
        if dc is None or dt_s not in dc["d2i"]:
            continue
        b0 = dc["d2i"][dt_s]
        op_px = float(dc["open"][b0])
        if not (np.isfinite(op_px) and op_px > 0.0 and dc["amt_yi"][b0] > 0.0):
            continue
        zt_px = float(dc["zt_px"][b0]) if np.isfinite(dc["zt_px"][b0]) else np.nan
        n_sig += 1
        if is_lim and np.isfinite(zt_px) and op_px >= zt_px - 0.005:
            n_miss += 1
            continue
        settled = sd.settle_subnew_exits(dc, c6_s, dt_s, op_px, exits, bars_map)
        tie_a = float(r.t1_amt) if np.isfinite(r.t1_amt) else float(r.amt_yi)
        for em, sr_d in settled.items():
            by_ex[em].append({
                "buy_date": dt_s, "sig_hhmm": 925, "buy_hhmm": 925,
                "exit_date": str(sr_d["exit_date"]), "exit_hhmm": int(sr_d["exit_hhmm"]),
                "code6": c6_s, "name": str(r.name), "mkt": str(r.mkt),
                "listed_days": int(r.listed_days), "fill_px": op_px,
                "gross_ret": float(sr_d["gross_ret"]), "tie_amt": tie_a, "tie_score": tie_a,
            })
    return {em: pd.DataFrame(rows) for em, rows in by_ex.items()}, n_sig, n_miss


def _flatten_row(pool_nm: str, rule_nm: str, ex_nm: str, cov_h2: float, n_sig_h2: int, n_miss_h2: int, res: dict[str, Any]) -> dict[str, Any]:
    h2, s09, s10, s11 = res["h2"], res["s09"], res["s10"], res["s11"]
    r2m, r1m, mo = res["r2m"], res["r1m"], res["monthly"]
    g = res["gates"]
    miss_rate = round(n_miss_h2 / max(1, n_sig_h2) * 100.0, 1) if n_sig_h2 else 0.0
    row = {
        "pool": pool_nm, "rule": rule_nm, "exit": ex_nm, "cov_h2_5m%": round(cov_h2, 1),
        "h2_sig_n": n_sig_h2, "h2_miss_zt%": miss_rate,
        "h2_dew_n": h2["dew_n"], "h2_s1_n": h2["s1_n"], "h2_wr%": h2["s1_wr%"], "h2_avg80%": h2["s1_avg80%"],
        "h2_nav80x": h2["s1_nav80x"], "h2_nav120x": h2["s1_nav120x"], "h2_mdd80%": h2["s1_mdd80%"],
        "h2_c300x": h2["c300_x"], "h2_ex300x": h2["s1_geo_ex300_x"],
        "h2_st1_tr": h2["stripTop1_tr_80x"], "h2_st3_tr": h2["stripTop3_tr_80x"],
        "h2_st1_ipo": h2["stripTop1_ipo_80x"], "h2_st3_ipo": h2["stripTop3_ipo_80x"],
        "h2_top1": h2["top1_code"], "win_mo_mtm": res["win_months_mtm"], "win_mo_dew": res["win_months_dew"],
        "s09_n": s09["s1_n"], "s09_80x": s09["s1_nav80x"], "s09_120x": s09["s1_nav120x"], "s09_c300x": s09["c300_x"], "s09_st1_tr": s09["stripTop1_tr_80x"], "s09_st3_tr": s09["stripTop3_tr_80x"], "s09_st1_ipo": s09["stripTop1_ipo_80x"],
        "s10_n": s10["s1_n"], "s10_80x": s10["s1_nav80x"], "s10_120x": s10["s1_nav120x"], "s10_c300x": s10["c300_x"], "s10_st1_tr": s10["stripTop1_tr_80x"], "s10_st3_tr": s10["stripTop3_tr_80x"], "s10_st1_ipo": s10["stripTop1_ipo_80x"],
        "s11_n": s11["s1_n"], "s11_80x": s11["s1_nav80x"], "s11_120x": s11["s1_nav120x"], "s11_c300x": s11["c300_x"], "s11_st1_tr": s11["stripTop1_tr_80x"],
        "r2m_s1_n": r2m["s1_n"], "r2m_avg80%": r2m["s1_avg80%"], "r2m_dew_n": r2m["dew_n"], "r2m_dew_m%": r2m["dew_mean80%"],
        "r1m_s1_n": r1m["s1_n"], "r1m_avg80%": r1m["s1_avg80%"], "r1m_dew_n": r1m["dew_n"], "r1m_dew_m%": r1m["dew_mean80%"],
        "h1_n": res["h1"]["s1_n"], "h1_80x": res["h1"]["s1_nav80x"],
        "y25_n": res["y25"]["s1_n"], "y25_80x": res["y25"]["s1_nav80x"],
        "y21_24_n": res["y21_24"]["s1_n"], "y21_24_80x": res["y21_24"]["s1_nav80x"],
        "pass_h2": g["pass_h2"], "pass_s09": g["pass_s09"], "pass_s10": g["pass_s10"], "pass_s11": g["pass_s11"],
        "pre_pass": g["pre_pass"], "near_pass": g["near_pass"],
    }
    for ym in ["2026-07", "2026-08", "2026-09", "2026-10", "2026-11", "2026-12"]:
        row[f"m_{ym[5:]}_mtm"] = mo[ym]["mtm_nav80x"]
        row[f"m_{ym[5:]}_s1n"] = mo[ym]["s1_n"]
        row[f"m_{ym[5:]}_dew_m"] = mo[ym]["dew_mean80%"]
    return row


def main() -> None:
    t0 = time.time()
    hs300, cal = sd.load_hs300_and_cal()
    sub_df, daily_idx, bars_map = sd.load_subnew_all()
    pools = build_pools(sub_df)

    # Precompute causal states & run all 9 5m rules once on all has_5m rows
    df_5m = sub_df[sub_df["has_5m"]].copy().reset_index(drop=True)
    states = {
        (str(r.date), str(r.code6)): sd.compute_5m_state(bars_map[(str(r.date), str(r.code6))])
        for r in df_5m.itertuples(index=False) if (str(r.date), str(r.code6)) in bars_map
    }
    rule_dfs: dict[tuple[str, str], pd.DataFrame] = {}
    rule_sigs: dict[str, set[tuple[str, str]]] = {}
    rule_miss: dict[str, set[tuple[str, str]]] = {}
    for rname, cfn in sr.SUBNEW_5M_RULES:
        by_ex: dict[str, list[dict[str, Any]]] = defaultdict(list)
        sigs, misses = set(), set()
        for r in df_5m.itertuples(index=False):
            dt_s, c6_s = str(r.date), str(r.code6)
            st, dc = states.get((dt_s, c6_s)), daily_idx.get(c6_s)
            if st is None or dc is None or dt_s not in dc["d2i"]:
                continue
            b0 = dc["d2i"][dt_s]
            pc = float(dc["pre_close"][b0]) if np.isfinite(dc["pre_close"][b0]) else float(st["day_open"])
            zt = float(dc["zt_px"][b0]) if np.isfinite(dc["zt_px"][b0]) else np.nan
            is_lim = (int(r.listed_days) >= 6) or (dt_s < "2023-04-10")
            res = sd.scan_first_signal(st, pc, zt, is_lim, cfn)
            if res["status"] == "NO_SIGNAL":
                continue
            sigs.add((dt_s, c6_s))
            if res["status"] != "FILLED":
                misses.add((dt_s, c6_s))
                continue
            settled = sd.settle_subnew_exits(dc, c6_s, dt_s, float(res["fill_px"]), EXITS_5M, bars_map)
            tie_a = float(r.t1_amt) if np.isfinite(r.t1_amt) else float(r.amt_yi)
            for em, sr_d in settled.items():
                by_ex[em].append({
                    "buy_date": dt_s, "sig_hhmm": int(res["sig_hhmm"]), "buy_hhmm": int(res["buy_hhmm"]),
                    "exit_date": str(sr_d["exit_date"]), "exit_hhmm": int(sr_d["exit_hhmm"]),
                    "code6": c6_s, "name": str(r.name), "mkt": str(r.mkt),
                    "listed_days": int(r.listed_days), "fill_px": float(res["fill_px"]),
                    "gross_ret": float(sr_d["gross_ret"]), "tie_amt": tie_a, "tie_score": tie_a,
                })
        rule_sigs[rname], rule_miss[rname] = sigs, misses
        for em in EXITS_5M:
            rule_dfs[(rname, em)] = pd.DataFrame(by_ex[em])
    print(f"[Track1 scan done in {time.time()-t0:.1f}s] 5m rows={len(df_5m):,}", flush=True)


    rows_5m: list[dict[str, Any]] = []
    rows_daily0925: list[dict[str, Any]] = []
    cache_cands: dict[tuple[str, str, str], pd.DataFrame] = {}

    for ptag, pdf, is_lim in pools:
        h2_pdf = pdf[pdf["date"] >= "2026-07-01"]
        cov_h2 = float(h2_pdf["has_5m"].mean() * 100.0) if len(h2_pdf) else 0.0
        pkeys = set(zip(pdf["date"].astype(str), pdf["code6"].astype(str)))
        pkeys_h2 = {(d, c) for d, c in pkeys if d >= "2026-07-01"}

        # A) 100% Daily PIT 09:25
        b0_d, b0_sig, b0_miss = eval_b0_0925(pdf, daily_idx, bars_map, is_lim, EXITS_DAILY, require_5m=False)
        for em in EXITS_DAILY:
            cdf = b0_d.get(em, pd.DataFrame())
            res = te.evaluate_transient_candidate(cdf, cal, hs300, daily_idx, is_ret_map=False)
            h2_s = sum(1 for r in pdf.itertuples(index=False) if str(r.date) >= "2026-07-01")
            rows_daily0925.append(_flatten_row(ptag, "B0_0925_Daily100", em, cov_h2, h2_s, 0, res))
            if res["gates"]["near_pass"]:
                cache_cands[(ptag, "B0_0925_Daily100", em)] = cdf

        # B) 5m-covered B0_0925 + 9 5m rules
        b0_5m, _, _ = eval_b0_0925(pdf, daily_idx, bars_map, is_lim, EXITS_5M, require_5m=True)
        for em in EXITS_5M:
            cdf = b0_5m.get(em, pd.DataFrame())
            res = te.evaluate_transient_candidate(cdf, cal, hs300, daily_idx, is_ret_map=False)
            rows_5m.append(_flatten_row(ptag, "B0_0925_5mCov", em, cov_h2, len(pkeys_h2), 0, res))
            if res["gates"]["near_pass"]:
                cache_cands[(ptag, "B0_0925_5mCov", em)] = cdf

        for rname, _ in sr.SUBNEW_5M_RULES:
            n_sig_h2 = len(rule_sigs[rname] & pkeys_h2)
            n_miss_h2 = len(rule_miss[rname] & pkeys_h2)
            for em in EXITS_5M:
                rdf = rule_dfs[(rname, em)]
                if rdf.empty:
                    sub_c = rdf
                else:
                    ks = list(zip(rdf["buy_date"], rdf["code6"]))
                    sub_c = rdf[[k in pkeys for k in ks]].copy()
                res = te.evaluate_transient_candidate(sub_c, cal, hs300, daily_idx, is_ret_map=False)
                rows_5m.append(_flatten_row(ptag, rname, em, cov_h2, n_sig_h2, n_miss_h2, res))
                if res["gates"]["near_pass"] or (ptag == "A2_d6_30_Shr_20cm" and rname == "BreakAMHigh_1030_1115" and em in ("N1C", "N1O", "N1_1030", "N2C")):
                    cache_cands[(ptag, rname, em)] = sub_c

    df_5m_res = pd.DataFrame(rows_5m)
    df_d_res = pd.DataFrame(rows_daily0925)
    df_5m_res.to_csv(sd.OUT_DIR / "subnew_transient_5m_matrix.csv", index=False)
    df_d_res.to_csv(sd.OUT_DIR / "subnew_transient_daily0925_matrix.csv", index=False)
    pickle.dump({"cache_cands": cache_cands}, open(sd.OUT_DIR / "subnew_near_pass_cands.pkl", "wb"), protocol=pickle.HIGHEST_PROTOCOL)

    print(f"[Track 1 DONE in {time.time()-t0:.1f}s] 5m_rows={len(df_5m_res)}, daily_rows={len(df_d_res)}", flush=True)
    for tag, df in [("5M MATRIX PRE_PASS", df_5m_res[df_5m_res["pre_pass"]]), ("DAILY0925 PRE_PASS", df_d_res[df_d_res["pre_pass"]])]:
        print(f"\n=== {tag} ({len(df)}) ===")
        if not df.empty:
            cols = ["pool", "rule", "exit", "cov_h2_5m%", "h2_s1_n", "h2_nav80x", "h2_nav120x", "h2_st1_tr", "h2_st3_tr", "s09_n", "s09_80x", "s10_n", "s10_80x", "s11_n", "s11_80x", "r1m_s1_n", "r1m_avg80%", "pass_h2", "pass_s09", "pass_s10", "pass_s11"]
            print(df.sort_values("h2_nav80x", ascending=False)[cols].head(25).to_string(index=False))
    print("\n=== TRACK 1 TOP 20 BY S09_80x (s09_n>=8) ===")
    s9 = df_5m_res[df_5m_res["s09_n"] >= 8].sort_values("s09_80x", ascending=False).head(20)
    print(s9[["pool", "rule", "exit", "cov_h2_5m%", "h2_s1_n", "h2_nav80x", "s09_n", "s09_80x", "s09_120x", "s09_st1_tr", "s09_st3_tr", "s10_n", "s10_80x", "r1m_s1_n", "r1m_avg80%", "m_10_mtm", "m_11_mtm", "m_12_mtm"]].to_string(index=False))


if __name__ == "__main__":
    main()
