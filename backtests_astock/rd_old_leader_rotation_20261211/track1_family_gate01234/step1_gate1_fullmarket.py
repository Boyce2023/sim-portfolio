#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_gate1_fullmarket.py — Gate 1 Unbiased Full-Market Scan across all 10 R1..R10 factors."""
from __future__ import annotations

import sys
import time
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from _t1_common import (
    CACHE_DIR, CMC_SW1, FEE_80, FEE_120, OUT_DIR, PURE_CONSUME_SW1, TECH_MFG_SW1,
    d15_eval_full, load_csi300, load_sfc_panel, load_sw_map,
)


def build_unbiased_transitions(sfc: pd.DataFrame, fdf: pd.DataFrame, sw_df: pd.DataFrame) -> pd.DataFrame:
    """Build strict PIT buyable board transitions (2021-01-04..2026-12-10), Simple2 exit with DT deferral."""
    _, _, c3_ret = load_csi300()
    c3_dts = sorted(c3_ret.keys())
    prev_c3 = {c3_dts[i]: c3_dts[i - 1] for i in range(1, len(c3_dts))}

    # Align factor rows 1-to-1 with sfc (sorted by code6, date)
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    fdf = fdf.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    assert len(sfc) == len(fdf) and (sfc["date"] == fdf["date"]).all() and (sfc["code6"] == fdf["code6"]).all()

    sw_lu = sw_df.set_index("code6")
    sw1_map = sw_lu["sw1"].to_dict()
    sw2_map = sw_lu["sw2"].to_dict()
    f_cols = [c for c in fdf.columns if c not in ("date", "code6")]
    f_arrs = {c: fdf[c].to_numpy() for c in f_cols}

    recs: list[dict[str, Any]] = []
    for c6, g in sfc.groupby("code6", sort=False):
        is_zt = g["is_zt"].fillna(False).to_numpy(bool)
        if not is_zt.any():
            continue
        idx = g.index.to_numpy()
        dts = g["date"].tolist()
        is_20 = (g["mkt"].iloc[0] == "20cm")
        op_lim = 0.195 if is_20 else 0.095
        is_st = g["is_st"].fillna(False).to_numpy(bool)
        ldays = g["listed_days"].fillna(0).to_numpy(int)
        op, cl = g["open"].to_numpy(float), g["close"].to_numpy(float)
        ac = g["adj_close"].to_numpy(float)
        op_r = g["open_ret"].fillna(0.0).to_numpy(float)
        amt = g["amt_yi"].fillna(0.0).to_numpy(float)
        is_yz = g["is_yizi"].fillna(False).to_numpy(bool)
        is_dt = g["is_dt"].fillna(False).to_numpy(bool)
        stk = g["streak"].fillna(0).to_numpy(int)
        sw1_v = sw1_map.get(c6, "未分类")
        sw2_v = sw2_map.get(c6, "未分类")
        n = len(dts)

        for i in range(1, n - 1):
            s = i - 1
            k = int(stk[s])
            if (not is_zt[s]) or k < 1:
                continue
            sd, bd = dts[s], dts[i]
            if bd < "2021-01-04" or is_st[s] or is_st[i] or ldays[s] <= 20:
                continue
            if op[i] <= 0 or cl[i] <= 0 or amt[i] <= 0 or (is_yz[i] and is_zt[i]) or op_r[i] >= op_lim:
                continue
            ao_i = ac[i] * (op[i] / cl[i])
            if not (ao_i > 0):
                continue

            # Simple2 exit: ride consecutive ZT after buy day; defer DT to next tradable open
            ex_i = i + 1
            if is_zt[i]:
                while ex_i < n - 1 and is_zt[ex_i]:
                    ex_i += 1
            dt_deferred = False
            while ex_i < n - 1 and is_dt[ex_i]:
                dt_deferred = True
                ex_i += 1
                if not (is_yz[ex_i] and is_dt[ex_i]):
                    break
            sp = (ac[ex_i] * (op[ex_i] / cl[ex_i])) if (dt_deferred and op[ex_i] > 0 and cl[ex_i] > 0) else ac[ex_i]
            if not (sp > 0):
                continue
            gross = sp / ao_i
            r80 = gross * (1.0 - FEE_80) - 1.0
            r120 = gross * (1.0 - FEE_120) - 1.0
            if not np.isfinite(r80):
                continue

            b_grp = ("20cm_1B" if k == 1 else "20cm_2B+") if is_20 else (
                "10cm_1B->2B" if k == 1 else ("10cm_2B->3B" if k == 2 else ("10cm_3B->4B" if k == 3 else "10cm_4B+"))
            )
            row = {
                "sig_date": sd, "buy_date": bd, "exit_date": dts[ex_i], "code6": c6,
                "grp": b_grp, "k": k, "is_20": is_20, "sw1": sw1_v, "sw2": sw2_v,
                "t1_amt_yi": float(amt[s]), "open_ret": float(op_r[i]), "b_zt": bool(is_zt[i]),
                "net_ret_080": float(r80), "net_ret_120": float(r120),
                "d0_c3_ret": float(c3_ret.get(prev_c3.get(bd, ""), 0.0)),
            }
            sig_idx = idx[s]
            for c in f_cols:
                row[c] = f_arrs[c][sig_idx]
            recs.append(row)
    return pd.DataFrame(recs)


def _eval_bucket_epochs(
    gdf: pd.DataFrame,
    bname: str,
    mask_fn,
    base_dew: dict[str, float],
    c300: dict[str, float],
    d2prev: dict[str, str],
    grp_name: str,
) -> list[dict[str, Any]]:
    sub_all = gdf[mask_fn(gdf).fillna(False).to_numpy(bool)]
    epochs = [
        ("21-24", sub_all["buy_date"] < "2025-01-01"),
        ("25", (sub_all["buy_date"] >= "2025-01-01") & (sub_all["buy_date"] <= "2025-12-31")),
        ("26_OOS", sub_all["buy_date"] >= "2026-01-01"),
        ("25-26", sub_all["buy_date"] >= "2025-01-01"),
        ("5Y", pd.Series(True, index=sub_all.index)),
    ]
    out: list[dict[str, Any]] = []
    for ep, em in epochs:
        se = sub_all[em]
        st = d15_eval_full(se, c300, d2prev, f"{grp_name}|{ep}|{bname}")
        dew = st["dew_avg%"] if st["n_raw"] > 0 else np.nan
        sp = round(dew - base_dew[ep], 2) if (np.isfinite(dew) and np.isfinite(base_dew[ep])) else np.nan
        se_ind = se[se["d0_c3_ret"] > -0.015]
        ind_dew = round(float(se_ind.groupby("buy_date")["net_ret_080"].mean().mean() * 100.0), 2) if not se_ind.empty else np.nan
        if not se.empty:
            top5_dts = set(se["buy_date"].value_counts().head(5).index)
            se_x5 = se[~se["buy_date"].isin(top5_dts)]
            x5_dew = round(float(se_x5.groupby("buy_date")["net_ret_080"].mean().mean() * 100.0), 2) if not se_x5.empty else np.nan
        else:
            x5_dew = np.nan
        st.update({
            "grp": grp_name, "epoch": ep, "bucket": bname,
            "dew_spread_pp": sp,
            "indep_dew%": ind_dew,
            "indep_sp_pp": round(ind_dew - base_dew[ep], 2) if (np.isfinite(ind_dew) and np.isfinite(base_dew[ep])) else np.nan,
            "ex_top5_dew%": x5_dew,
            "ex_top5_sp_pp": round(x5_dew - base_dew[ep], 2) if (np.isfinite(x5_dew) and np.isfinite(base_dew[ep])) else np.nan,
        })
        out.append(st)
    return out


def _add_r9_paired_flags(fm: pd.DataFrame) -> pd.DataFrame:
    """Flag (sig_date, sw2) pairs where BOTH an old leader and a fresh face are buyable in the same grp."""
    out = fm.copy()
    g_old = out["R9_old_leader_crowding"] == 1
    g_frs = out["R9_fresh_crowded_by_old"] == 1
    has_old = out.assign(_o=g_old).groupby(["grp", "sig_date", "sw2"])["_o"].transform("any")
    has_frs = out.assign(_f=g_frs).groupby(["grp", "sig_date", "sw2"])["_f"].transform("any")
    both = has_old & has_frs & (out["sw2"] != "未分类")
    out["R9_paired_old"] = (both & g_old).astype(np.int8)
    out["R9_paired_fresh"] = (both & g_frs).astype(np.int8)
    return out


def run_gate1_scan(fm: pd.DataFrame) -> pd.DataFrame:
    c300, d2prev, _ = load_csi300()
    fm = _add_r9_paired_flags(fm)
    fm["r8_active"] = (fm["gap_self_2b"] >= 15) & (fm["gap_self_2b"] <= 120) & fm["r8_ratio"].notna()

    archetypes = [
        ("10cm_1B->2B", fm[fm["grp"] == "10cm_1B->2B"]),
        ("10cm_2B->3B", fm[fm["grp"] == "10cm_2B->3B"]),
        ("10cm_3B+", fm[fm["grp"].isin(["10cm_3B->4B", "10cm_4B+"])]),
        ("10cm_3B->4B", fm[fm["grp"] == "10cm_3B->4B"]),
        ("10cm_4B+", fm[fm["grp"] == "10cm_4B+"]),
        ("20cm_1B", fm[fm["grp"] == "20cm_1B"]),
        ("20cm_2B+", fm[fm["grp"] == "20cm_2B+"]),
    ]

    buckets = [
        ("R1_sw2_old_top_15_180", lambda d: d["R1_sw2_old_top_15_180"] == 1),
        ("R2_sw2_old_top_15_60", lambda d: d["R2_sw2_old_top_15_60"] == 1),
        ("R3_sw2_old_top_61_180", lambda d: d["R3_sw2_old_top_61_180"] == 1),
        ("R4_cmc_old_15_180", lambda d: d["R4_cmc_old_15_180"] == 1),
        ("R4_ctrl_cmc_fresh", lambda d: d["sw1"].isin(CMC_SW1) & (d["R7_fresh_in_active_sw2_180"] == 1)),
        ("R5_pure_consume_old_15_180", lambda d: d["R5_pure_consume_old_15_180"] == 1),
        ("R5_ctrl_consume_fresh", lambda d: d["sw1"].isin(PURE_CONSUME_SW1) & (d["R7_fresh_in_active_sw2_180"] == 1)),
        ("R6_tech_mfg_old_15_180", lambda d: d["R6_tech_mfg_old_15_180"] == 1),
        ("R6_ctrl_tech_fresh", lambda d: d["sw1"].isin(TECH_MFG_SW1) & (d["R7_fresh_in_active_sw2_180"] == 1)),
        ("R7_fresh_in_active_sw2_180", lambda d: d["R7_fresh_in_active_sw2_180"] == 1),
        ("R7_fresh_in_active_sw2_500", lambda d: d["R7_fresh_in_active_sw2_500"] == 1),
        ("R7_ctrl_old3b_in_active_sw2", lambda d: (d["gap_sw2_3b"] >= 15) & (d["gap_sw2_3b"] <= 180) & (d["gap_self_3b"] <= 180)),
        ("R8_overhead_trap_old", lambda d: d["R8_overhead_trap_old"] == 1),
        ("R8_mid_085_095", lambda d: d["r8_active"] & (d["r8_ratio"] > 0.85) & (d["r8_ratio"] < 0.95)),
        ("R8_breakout_old", lambda d: d["R8_breakout_old"] == 1),
        ("R8_bin1_le075", lambda d: d["r8_active"] & (d["r8_ratio"] <= 0.75)),
        ("R8_bin2_075_085", lambda d: d["r8_active"] & (d["r8_ratio"] > 0.75) & (d["r8_ratio"] <= 0.85)),
        ("R8_bin3_085_095", lambda d: d["r8_active"] & (d["r8_ratio"] > 0.85) & (d["r8_ratio"] < 0.95)),
        ("R8_bin4_095_105", lambda d: d["r8_active"] & (d["r8_ratio"] >= 0.95) & (d["r8_ratio"] < 1.05)),
        ("R8_bin5_ge105", lambda d: d["r8_active"] & (d["r8_ratio"] >= 1.05)),
        ("R9_old_leader_crowding", lambda d: d["R9_old_leader_crowding"] == 1),
        ("R9_fresh_crowded_by_old", lambda d: d["R9_fresh_crowded_by_old"] == 1),
        ("R9_paired_old", lambda d: d["R9_paired_old"] == 1),
        ("R9_paired_fresh", lambda d: d["R9_paired_fresh"] == 1),
        ("R10a_sub_old_15_180", lambda d: d["R10a_sub_old_15_180"] == 1),
        ("R10a_sub_fresh", lambda d: d["R10a_sub_fresh"] == 1),
        ("R10b_kpl_old_15_180", lambda d: d["R10b_kpl_old_15_180"] == 1),
        ("R10b_kpl_fresh", lambda d: d["R10b_kpl_fresh"] == 1),
    ]

    all_rows: list[dict[str, Any]] = []
    for gname, gdf in archetypes:
        if gdf.empty:
            continue
        base_rows = _eval_bucket_epochs(
            gdf, "00_BASE", lambda d: pd.Series(True, index=d.index),
            {"21-24": 0.0, "25": 0.0, "26_OOS": 0.0, "25-26": 0.0, "5Y": 0.0},
            c300, d2prev, gname,
        )
        base_dew = {r["epoch"]: float(r["dew_avg%"] or 0.0) for r in base_rows}
        for r in base_rows:
            r["dew_spread_pp"] = 0.0
            r["indep_sp_pp"] = round((r["indep_dew%"] or 0.0) - base_dew[r["epoch"]], 2) if np.isfinite(r["indep_dew%"]) else np.nan
            r["ex_top5_sp_pp"] = round((r["ex_top5_dew%"] or 0.0) - base_dew[r["epoch"]], 2) if np.isfinite(r["ex_top5_dew%"]) else np.nan
        all_rows.extend(base_rows)
        for bname, bfn in buckets:
            all_rows.extend(_eval_bucket_epochs(gdf, bname, bfn, base_dew, c300, d2prev, gname))
    return pd.DataFrame(all_rows)


def main() -> None:
    t0 = time.time()
    sfc = load_sfc_panel()
    fdf = pd.read_parquet(CACHE_DIR / "pit_old_leader_10f.parquet")
    sw_df = load_sw_map()
    fm = build_unbiased_transitions(sfc, fdf, sw_df)
    fm.to_parquet(CACHE_DIR / "unbiased_transitions_5y.parquet", index=False)
    print(f"[Step1] Built unbiased transitions n={len(fm):,} ({fm['buy_date'].min()}..{fm['buy_date'].max()}) in {time.time()-t0:.1f}s", flush=True)

    res = run_gate1_scan(fm)
    res.to_csv(OUT_DIR / "gate1_family.csv", index=False)
    print(f"[Step1 DONE in {time.time()-t0:.1f}s] saved gate1_family.csv rows={len(res)}", flush=True)

    # Print robust Gate 1 hits (both 21-24 and 25-26 >= +0.30pp or <= -0.30pp, indep & ex_top5 same sign)
    piv = res[res["epoch"].isin(["21-24", "25-26", "26_OOS"])].pivot(
        index=["grp", "bucket"], columns="epoch", values=["n_raw", "dew_avg%", "dew_spread_pp", "indep_sp_pp", "ex_top5_sp_pp"]
    )
    hits = []
    for (g, b), row in piv.iterrows():
        if b == "00_BASE":
            continue
        s1, s2 = row[("dew_spread_pp", "21-24")], row[("dew_spread_pp", "25-26")]
        i1, i2 = row[("indep_sp_pp", "21-24")], row[("indep_sp_pp", "25-26")]
        x1, x2 = row[("ex_top5_sp_pp", "21-24")], row[("ex_top5_sp_pp", "25-26")]
        n1, n2 = row[("n_raw", "21-24")], row[("n_raw", "25-26")]
        if n1 >= 15 and n2 >= 15 and np.isfinite(s1) and np.isfinite(s2):
            pos = (s1 >= 0.30 and s2 >= 0.30 and i1 > 0 and i2 > 0 and x1 > 0 and x2 > 0)
            neg = (s1 <= -0.30 and s2 <= -0.30 and i1 < 0 and i2 < 0 and x1 < 0 and x2 < 0)
            if pos or neg:
                hits.append((g, b, "POS" if pos else "NEG", int(n1), round(s1, 2), int(n2), round(s2, 2), round(row[("dew_spread_pp", "26_OOS")], 2)))
    print("Gate 1 robust hits (|sp|>=0.30pp both eras, indep & ex_top5 aligned):", len(hits))
    for h in hits:
        print(" ", h)


if __name__ == "__main__":
    main()
