#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3_stage3_deep_probe.py
Exhaustive clean probe of remaining physical hypotheses for Engine 3:
1) Focused non-crowded plate (plate_zt_cnt in [3,4] / [3,5]) for 10cm_2B & 10cm_1B & 20cm_1B
2) Double-Yizi spillover (W1_T & W1_T1 both yizi) vs W2_hr10 vs W3_strict
3) Additional exit rules: H3_CLOSE, H5_CLOSE, TP7_ZTR (+0.30% buffer), TP10_ZTR (+0.30% buffer), T2_OPEN
4) IS-only disciplined pockets tested blindly on PRE / OOS_ALL / OOS_ex924 / Y25_26 + ex3
5) Full V23.0 overlap & 0-squeeze-out incremental check on top candidates
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e3_data_loader as dl  # noqa: E402
import e3_eval_lib as el  # noqa: E402
import e3_stage1_extract as s1  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True


def add_extra_exits(df: pd.DataFrame, d: dict[str, Any]) -> pd.DataFrame:
    """Add TP7_ZTR, TP10_ZTR (with +0.30% penetration buffer), T2_OPEN, H3_CLOSE, H5_CLOSE for buyable_open_t1==1."""
    out = df.copy()
    T = d["T"]
    ht = d["has_trade"]
    ao, ah, ac = d["adj_open"], d["adj_high"], d["adj_close"]
    oraw, dt_px = d["open_raw"], d["dt_px"]
    is_zt, is_ldt = d["is_zt"], d["is_locked_dt"]
    zt_px_adj = np.where(d["qfq"] > 0, d["zt_px"] / d["qfq"], np.nan)

    n = len(out)
    g_tp7, ex_tp7 = np.full(n, np.nan), np.full(n, -1, dtype=np.int32)
    g_tp10, ex_tp10 = np.full(n, np.nan), np.full(n, -1, dtype=np.int32)
    g_t2o, ex_t2o = np.full(n, np.nan), np.full(n, -1, dtype=np.int32)
    g_h3, ex_h3 = np.full(n, np.nan), np.full(n, -1, dtype=np.int32)
    g_h5, ex_h5 = np.full(n, np.nan), np.full(n, -1, dtype=np.int32)

    t1_arr = out["t1"].to_numpy(np.int32)
    j_arr = out["j"].to_numpy(np.int32)
    buy_arr = out["buyable_open_t1"].to_numpy(np.int32)

    for idx in range(n):
        if buy_arr[idx] != 1:
            continue
        t1, j = int(t1_arr[idx]), int(j_arr[idx])
        if t1 + 1 >= T:
            continue
        p_in = float(ao[t1, j])
        if not (p_in > 0 and np.isfinite(p_in)):
            continue

        def _defer_c(tgt: int) -> tuple[float, int]:
            tgt = min(max(tgt, t1 + 1), T - 1)
            for r in range(25):
                tk = tgt + r
                if tk >= T:
                    break
                if ht[tk, j] and (not is_ldt[tk, j]) and np.isfinite(ac[tk, j]) and ac[tk, j] > 0:
                    return float(ac[tk, j] / p_in - 1.0), tk
            return np.nan, -1

        def _tp_ztr(tp: float) -> tuple[float, int]:
            t2 = t1 + 1
            if ht[t2, j] and is_zt[t2, j]:
                for k in range(1, 11):
                    tk = t1 + k
                    if tk >= T:
                        return _defer_c(T - 1)
                    if ht[tk, j] and (not is_zt[tk, j]):
                        return _defer_c(tk)
            if ht[t2, j] and (not is_ldt[t2, j]):
                tgt_px = p_in * (1.0 + tp)
                sell_o = np.isfinite(dt_px[t2, j]) and (oraw[t2, j] > dt_px[t2, j] + 0.005)
                if sell_o and np.isfinite(ao[t2, j]) and ao[t2, j] >= tgt_px:
                    return float(ao[t2, j] / p_in - 1.0), t2
                zk = float(zt_px_adj[t2, j]) if np.isfinite(zt_px_adj[t2, j]) else 1e18
                need_ah = min(tgt_px * 1.003, zk - 1e-4)
                if np.isfinite(ah[t2, j]) and ah[t2, j] >= need_ah:
                    return tp, t2
            return _defer_c(t2)

        g_tp7[idx], ex_tp7[idx] = _tp_ztr(0.07)
        g_tp10[idx], ex_tp10[idx] = _tp_ztr(0.10)
        g_h3[idx], ex_h3[idx] = _defer_c(t1 + 2)
        g_h5[idx], ex_h5[idx] = _defer_c(t1 + 4)

        # T2_OPEN
        for r in range(1, 25):
            tk = t1 + r
            if tk >= T:
                break
            if ht[tk, j] and np.isfinite(ao[tk, j]) and ao[tk, j] > 0 and np.isfinite(dt_px[tk, j]) and (oraw[tk, j] > dt_px[tk, j] + 0.005):
                g_t2o[idx], ex_t2o[idx] = float(ao[tk, j] / p_in - 1.0), tk
                break

    out["g_tp7"], out["ex_tp7"] = g_tp7, ex_tp7
    out["g_tp10"], out["ex_tp10"] = g_tp10, ex_tp10
    out["g_t2o"], out["ex_t2o"] = g_t2o, ex_t2o
    out["g_h3"], out["ex_h3"] = g_h3, ex_h3
    out["g_h5"], out["ex_h5"] = g_h5, ex_h5
    return out


def eval_cfg(name: str, sub: pd.DataFrame, rcol: str, ecol: str, rkcol: str) -> dict[str, Any]:
    row = {"name": name, "n_8y": int(len(sub))}
    for pn, lo, hi, ex9 in [
        ("PRE", "2018-04-03", "2020-12-31", False),
        ("IS", "2021-01-01", "2023-12-31", False),
        ("OOS", "2024-01-01", "2026-12-01", False),
        ("EX9", "2024-01-01", "2026-12-01", True),
        ("Y25", "2025-01-01", "2026-12-01", False),
    ]:
        w = sub[(sub["buy_date"] >= lo) & (sub["buy_date"] <= hi)]
        if ex9:
            w = w[~((w["buy_date"] >= "2024-09-24") & (w["buy_date"] <= "2024-11-15"))]
        s = w[np.isfinite(w[rcol]) & (w[ecol] > w["t1"])].copy()
        if s.empty:
            row[f"{pn}_n"] = 0
            row[f"{pn}_m30"] = 0.0
            row[f"{pn}_x30"] = 1.0
            row[f"{pn}_x100"] = 1.0
            row[f"{pn}_ex3_100"] = 1.0
            continue
        s = s.sort_values(["t1", rkcol], ascending=[True, False]).groupby("t1", sort=True).head(1)
        g = s[rcol].to_numpy(float)
        ex_i = s[ecol].to_numpy(int)
        t1_i = s["t1"].to_numpy(int)
        s1_g, free = [], -1
        for k in range(len(g)):
            if t1_i[k] >= free:
                s1_g.append(g[k])
                free = ex_i[k] + 1
        s1_ga = np.asarray(s1_g, dtype=float)
        n30 = (1.0 + s1_ga) * 0.997 - 1.0
        n100 = (1.0 + s1_ga) * 0.990 - 1.0
        n120 = (1.0 + s1_ga) * 0.988 - 1.0
        ex3_100 = float(np.prod(1.0 + np.sort(n100)[:-3])) if len(n100) > 3 else 1.0
        row[f"{pn}_n"] = len(s1_ga)
        row[f"{pn}_wr"] = round(float((n30 > 0).mean() * 100.0), 1)
        row[f"{pn}_m30"] = round(float(n30.mean() * 100.0), 2)
        row[f"{pn}_x30"] = round(float(np.prod(1.0 + n30)), 3)
        row[f"{pn}_x100"] = round(float(np.prod(1.0 + n100)), 3)
        row[f"{pn}_x120"] = round(float(np.prod(1.0 + n120)), 3)
        row[f"{pn}_ex3_100"] = round(ex3_100, 3)
    return row


def main() -> None:
    d = dl.load_8y_pit_data(use_cache=True)
    df = pd.read_parquet(dl.CACHE_DIR / "e3_candidates_8y.parquet")
    df = add_extra_exits(df, d)
    df.to_parquet(dl.CACHE_DIR / "e3_candidates_8y_ext.parquet", index=False)

    clean = df[(df["veto_t1"] == 0) & (df["buyable_open_t1"] == 1) & (df["cand_is_ow_t"] == 0)].copy()
    clean["rk_small"] = -clean["cand_amt_yi"].fillna(10.0) * 0.001
    clean["rk_lowpos"] = -clean["cand_pos60"].fillna(0.5)
    clean["rk_early"] = -clean["fst_sec"].fillna(99999).astype(float)

    cands = []
    # 1. Test non-crowded plate_zt_cnt in [3,4] vs >=5 across pools & exits
    for pool, rc, ec in [
        ("10cm_2B", "g_ztr", "ex_ztr"),
        ("10cm_2B", "g_tp7", "ex_tp7"),
        ("10cm_2B", "g_tp10", "ex_tp10"),
        ("10cm_1B", "g_tp7", "ex_tp7"),
        ("10cm_1B", "g_ztr", "ex_ztr"),
        ("20cm_1B", "g_20cm", "ex_20cm"),
        ("20cm_1B", "g_t2c", "ex_t2c"),
        ("20cm_1B", "g_tp10", "ex_tp10"),
    ]:
        sp = clean[(clean["pool"] == pool) & (clean["gap_t1_pct"].between(-5.0, 6.0))]
        cands.append((f"{pool}_all_{rc}", sp, rc, ec, "rk_small"))
        cands.append((f"{pool}_pzt34_{rc}", sp[sp["plate_zt_cnt"].between(3, 4)], rc, ec, "rk_small"))
        cands.append((f"{pool}_pzt5p_{rc}", sp[sp["plate_zt_cnt"] >= 5], rc, ec, "rk_small"))
        cands.append((f"{pool}_W1BothYizi_{rc}", sp[(sp["W1_T_yizi"] == 1) & (sp["W1_T1_yizi"] == 1)], rc, ec, "rk_small"))
        cands.append((f"{pool}_W2hr10_{rc}", sp[sp["W2_hr10"] == 1], rc, ec, "rk_small"))
        cands.append((f"{pool}_W3strict_{rc}", sp[sp["W3_strict"] == 1], rc, ec, "rk_small"))

    # 2. Specific IS-motivated hypotheses on 20cm_1B + W3_strict (from W3_strict IS factor scan!)
    sp20_w3 = clean[(clean["pool"] == "20cm_1B") & (clean["W3_strict"] == 1) & (clean["gap_t1_pct"].between(-5.0, 8.0))].copy()
    sp20_w3["sc_w3"] = (
        np.where(sp20_w3["cand_zt60d"] >= 2, 2, 0)
        + np.where((sp20_w3["n_kpl_plates"] == 1) & (sp20_w3["has_kpl_plus_tag"] == 0), 2, 0)
        + np.where(sp20_w3["cand_pos60"] <= 0.70, 1, 0)
        + np.where(sp20_w3["plate_zt_cnt"] <= 5, 1, 0)
        + np.where(sp20_w3["gap_t1_pct"].between(-2.0, 5.0), 1, 0)
    )
    sp20_w3["rk_w3"] = sp20_w3["sc_w3"] - 0.001 * sp20_w3["cand_amt_yi"].clip(0, 50)
    cands.append(("20cm_W3Strict_sc>=2_20cmTree", sp20_w3[sp20_w3["sc_w3"] >= 2], "g_20cm", "ex_20cm", "rk_w3"))
    cands.append(("20cm_W3Strict_sc>=3_20cmTree", sp20_w3[sp20_w3["sc_w3"] >= 3], "g_20cm", "ex_20cm", "rk_w3"))
    cands.append(("20cm_W3Strict_sc>=2_T2C", sp20_w3[sp20_w3["sc_w3"] >= 2], "g_t2c", "ex_t2c", "rk_w3"))
    cands.append(("20cm_W3Strict_sc>=3_T2C", sp20_w3[sp20_w3["sc_w3"] >= 3], "g_t2c", "ex_t2c", "rk_w3"))
    cands.append(("20cm_W3Strict_sc>=2_TP10", sp20_w3[sp20_w3["sc_w3"] >= 2], "g_tp10", "ex_tp10", "rk_w3"))

    # 3. Specific IS-motivated hypothesis on 10cm_2B + plate_zt_cnt in [3,4] + gap [-5, +3]
    sp2b = clean[(clean["pool"] == "10cm_2B") & (clean["plate_zt_cnt"].between(3, 4)) & (clean["gap_t1_pct"].between(-5.0, 3.0))].copy()
    cands.append(("10cm2B_pzt34_gap[-5,+3]_ZTR", sp2b, "g_ztr", "ex_ztr", "rk_small"))
    cands.append(("10cm2B_pzt34_gap[-5,+3]_TP7", sp2b, "g_tp7", "ex_tp7", "rk_small"))
    cands.append(("10cm2B_pzt34_gap[-5,+3]_T2C", sp2b, "g_t2c", "ex_t2c", "rk_small"))

    # 4. 10cm_1B lowpos <= 0.45 + gap [-5, 0] + non-crowded
    sp1b_lp = clean[(clean["pool"] == "10cm_1B") & (clean["cand_pos60"] <= 0.45) & (clean["gap_t1_pct"].between(-5.0, 2.0))].copy()
    cands.append(("10cm1B_pos60<=45_gap[-5,+2]_ZTR", sp1b_lp, "g_ztr", "ex_ztr", "rk_lowpos"))
    cands.append(("10cm1B_pos60<=45_gap[-5,+2]_TP7", sp1b_lp, "g_tp7", "ex_tp7", "rk_lowpos"))
    cands.append(("10cm1B_pos60<=45_gap[-5,+2]_H3C", sp1b_lp, "g_h3", "ex_h3", "rk_lowpos"))

    rows = [eval_cfg(nm, sub, rc, ec, rkc) for nm, sub, rc, ec, rkc in cands]
    rdf = pd.DataFrame(rows)
    rdf.to_csv(dl.CACHE_DIR / "stage3_probe.csv", index=False)

    print("=== TOP 20 BY IS_x30 (MIN IS_n >= 15) ===")
    top_is = rdf[rdf["IS_n"] >= 15].sort_values("IS_x30", ascending=False).head(20)
    cols = ["name", "PRE_n", "PRE_x100", "IS_n", "IS_wr", "IS_x30", "IS_x100", "EX9_n", "EX9_wr", "EX9_x100", "EX9_x120", "EX9_ex3_100", "Y25_n", "Y25_x100"]
    print(top_is[cols].to_string(index=False))

    print("\n=== ANY CONFIG PASSING PRE_x100>1.0 AND IS_x100>1.0 AND EX9_x100>1.0 AND Y25_x100>1.0? ===")
    pass_all = rdf[(rdf["PRE_x100"] > 1.0) & (rdf["IS_x100"] > 1.0) & (rdf["EX9_x100"] > 1.0) & (rdf["Y25_x100"] > 1.0)]
    print(f"Count passing all 4 periods at 100bps: {len(pass_all)}")
    if not pass_all.empty:
        print(pass_all[cols].to_string(index=False))

    print("\n=== ANY CONFIG PASSING IS_x100>1.0 AND EX9_x100>1.0 AND EX9_ex3_100>1.0? ===")
    pass_2 = rdf[(rdf["IS_x100"] > 1.0) & (rdf["EX9_x100"] > 1.0) & (rdf["EX9_ex3_100"] > 1.0)]
    print(f"Count passing IS+EX9+EX3 at 100bps: {len(pass_2)}")
    if not pass_2.empty:
        print(pass_2[cols].to_string(index=False))


if __name__ == "__main__":
    main()
