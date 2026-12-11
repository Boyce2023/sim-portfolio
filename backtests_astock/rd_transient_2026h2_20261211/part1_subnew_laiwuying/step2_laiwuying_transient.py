#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_laiwuying_transient.py — Track 2 Laiwuying 2026H2/S09/S10/S11 multi-window transient audit."""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _lwy_helper as lh  # noqa: E402
import _transient_eval_lib as te  # noqa: E402


def _flatten_lwy(pool_nm: str, nr: str, xr: str, n_sig_h2: int, n_miss_h2: int, res: dict[str, Any], hist: dict[str, Any] | None = None) -> dict[str, Any]:
    h2, s09, s10, s11 = res["h2"], res["s09"], res["s10"], res["s11"]
    r2m, r1m, mo, g = res["r2m"], res["r1m"], res["monthly"], res["gates"]
    miss_rate = round(n_miss_h2 / max(1, n_sig_h2 + n_miss_h2) * 100.0, 1) if (n_sig_h2 + n_miss_h2) else 0.0
    row = {
        "pool": pool_nm, "rule": nr, "exit": xr, "cov_h2_5m%": 100.0,
        "h2_sig_n": n_sig_h2 + n_miss_h2, "h2_miss_zt%": miss_rate,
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
        "h1_n": hist["h1"]["s1_n"] if hist else np.nan, "h1_80x": hist["h1"]["s1_nav80x"] if hist else np.nan,
        "y25_n": hist["y25"]["s1_n"] if hist else np.nan, "y25_80x": hist["y25"]["s1_nav80x"] if hist else np.nan,
        "y21_24_n": hist["y21_24"]["s1_n"] if hist else np.nan, "y21_24_80x": hist["y21_24"]["s1_nav80x"] if hist else np.nan,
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
    fills_all, miss_df, m, stk, cal_all, hs300_map = lh.load_lwy_pkg_with_extra()
    fills_h2 = fills_all[fills_all["buy_date"] >= te.H2_LO].copy()
    miss_h2 = miss_df[miss_df["buy_date"] >= te.H2_LO].copy() if not miss_df.empty else miss_df

    rows_out: list[dict[str, Any]] = []
    hist_targets: list[tuple[str, str, str]] = []
    for (nr, xr), sub_nx in fills_h2.groupby(["node_rule", "exit_rule"], sort=False):
        ms_n = miss_h2[miss_h2["node_rule"] == nr] if not miss_h2.empty else miss_h2
        for pl in lh.LWY_POOLS:
            sub_p = sub_nx[sub_nx[pl]].copy()
            n_miss = int(ms_n[pl].sum()) if not ms_n.empty else 0
            res = te.eval_transient_fast_h2(sub_p, cal_all, hs300_map, stk, is_ret_map=True)
            is_star = (pl == "C2_NonZT_20cm" and nr == "L3_PanicReversalBar") or (pl in ("C0_AllQueue", "C4a_LHB_YouziPos", "C5_Strict_Top1") and nr == "B0_0925_OpenDirect")
            if res["gates"]["near_pass"] or is_star:
                hist_targets.append((pl, nr, xr))
            rows_out.append(_flatten_lwy(pl, nr, xr, len(sub_p), n_miss, res))

    # Backfill 2026H1 / 2025 / 21-24 regime baseline for near_pass & top candidates
    df_res = pd.DataFrame(rows_out)
    top_keys = set(hist_targets) | set(
        zip(df_res.sort_values("h2_nav80x", ascending=False).head(30)["pool"],
            df_res.sort_values("h2_nav80x", ascending=False).head(30)["rule"],
            df_res.sort_values("h2_nav80x", ascending=False).head(30)["exit"])
    ) | set(
        zip(df_res[df_res["s09_n"] >= 8].sort_values("s09_80x", ascending=False).head(20)["pool"],
            df_res[df_res["s09_n"] >= 8].sort_values("s09_80x", ascending=False).head(20)["rule"],
            df_res[df_res["s09_n"] >= 8].sort_values("s09_80x", ascending=False).head(20)["exit"])
    )

    cache_cands: dict[tuple[str, str, str], pd.DataFrame] = {}
    for (pl, nr, xr) in sorted(top_keys):
        sub_full = fills_all[(fills_all["node_rule"] == nr) & (fills_all["exit_rule"] == xr) & fills_all[pl]].copy()
        cache_cands[(pl, nr, xr)] = sub_full
        h1 = te.eval_single_window(sub_full, cal_all, hs300_map, stk, "2026-01-01", "2026-06-30", is_ret_map=True)
        y25 = te.eval_single_window(sub_full, cal_all, hs300_map, stk, "2025-01-01", "2025-12-31", is_ret_map=True)
        y21 = te.eval_single_window(sub_full, cal_all, hs300_map, stk, "2021-01-04", "2024-12-31", is_ret_map=True)
        mk = (df_res["pool"] == pl) & (df_res["rule"] == nr) & (df_res["exit"] == xr)
        df_res.loc[mk, ["h1_n", "h1_80x", "y25_n", "y25_80x", "y21_24_n", "y21_24_80x"]] = [
            h1["s1_n"], h1["s1_nav80x"], y25["s1_n"], y25["s1_nav80x"], y21["s1_n"], y21["s1_nav80x"],
        ]

    out_dir = Path(__file__).resolve().parent
    df_res.to_csv(out_dir / "laiwuying_transient_matrix.csv", index=False)
    pickle.dump({"cache_cands": cache_cands}, open(out_dir / "lwy_near_pass_cands.pkl", "wb"), protocol=pickle.HIGHEST_PROTOCOL)

    print(f"[Track 2 DONE in {time.time()-t0:.1f}s] rows={len(df_res):,}", flush=True)
    pp = df_res[df_res["pre_pass"]]
    print(f"=== TRACK 2 PRE_PASS ({len(pp)}) ===")
    cols = ["pool", "rule", "exit", "h2_s1_n", "h2_nav80x", "h2_nav120x", "h2_st1_tr", "h2_st3_tr", "s09_n", "s09_80x", "s10_n", "s10_80x", "s11_n", "s11_80x", "r1m_s1_n", "r1m_avg80%", "pass_h2", "pass_s09", "pass_s10", "pass_s11"]
    if not pp.empty:
        print(pp.sort_values("h2_nav80x", ascending=False)[cols].head(25).to_string(index=False))
    print("\n=== TRACK 2 TOP 20 BY H2_NAV80x (h2_s1_n>=8) ===")
    t20 = df_res[df_res["h2_s1_n"] >= 8].sort_values("h2_nav80x", ascending=False).head(20)
    print(t20[cols].to_string(index=False))
    print("\n=== TRACK 2 TOP 20 BY S09_80x (s09_n>=6) ===")
    s9 = df_res[df_res["s09_n"] >= 6].sort_values("s09_80x", ascending=False).head(20)
    print(s9[cols].to_string(index=False))


if __name__ == "__main__":
    main()
