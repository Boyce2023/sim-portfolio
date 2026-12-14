#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Deep verify: (1) Exact killed monsters in Dim1, (2) Clean 000030-grade anti-fake, (3) True single-slot MTM for Dim5 conditional exits."""
from __future__ import annotations
import json, pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mech_loader as ml  # noqa: E402

def _sim_cond_exit_1slot(df: pd.DataFrame, alt_mask: np.ndarray, alt_mode: str, strat: str, cal: list[str], c300: np.ndarray, sfc_by_c: dict) -> dict:
    """True single-slot MTM simulation switching exit rule ONLY when alt_mask is True (strictly <=T0 known)."""
    rows = []
    for idx, r in df.iterrows():
        use_alt = bool(alt_mask[idx])
        if not use_alt:
            rows.append(r.to_dict())
            continue
        bd, c6 = str(r["dt"])[:10], str(r["c6"]).zfill(6)
        tup = sfc_by_c.get(c6)
        if tup is None or bd not in tup[1]:
            rows.append(r.to_dict())
            continue
        dts, d2i, ao, ac, apc, zt, dt_a, m5 = tup
        i0 = d2i[bd]
        n = len(dts)
        buy_px = float(ao[i0])
        if buy_px <= 0:
            rows.append(r.to_dict())
            continue
        # Simulate alt exit day k (with limit-down deferral)
        if alt_mode == "true_yang":
            k = i0 + 1
            while k < n - 1 and (k - i0) < 5:
                if zt[k] == 1 or (ac[k] > ao[k] and ac[k] > apc[k]):
                    k += 1
                else:
                    break
        elif alt_mode == "first_yin_ma5":
            nz, k = 0, i0 + 1
            while k < n - 1 and (k - i0) < 10:
                if zt[k] == 1:
                    k += 1
                    continue
                nz += 1
                if nz == 1 and np.isfinite(m5[k]) and ac[k] >= m5[k] and dt_a[k] == 0:
                    k += 1
                else:
                    break
        else:  # t3_close
            k = min(i0 + 3, n - 1)
        while k < n - 1 and dt_a[k] == 1:
            k += 1
        # Build exact daily MTM pairs from i0..k
        mtm = []
        prev_px = buy_px
        for j in range(i0, k + 1):
            px = float(ac[j])
            mv = px / prev_px if prev_px > 0 else 1.0
            if j == k:
                mv *= 0.997  # 30bps in mtm_pairs_030, 80bps adjusted by _pick_and_daily ratio
            mtm.append((str(dts[j]), float(mv)))
            prev_px = px
        r30 = (float(ac[k]) / buy_px) * 0.997 - 1.0
        r80 = (float(ac[k]) / buy_px) * 0.992 - 1.0
        d_new = r.to_dict()
        d_new["exit_dt"] = str(dts[k])
        d_new["exit_hhmm"] = 1500
        d_new["exit_at_open"] = False
        d_new["net_ret_030"] = float(r30)
        d_new["net_ret_080"] = float(r80)
        d_new["mtm_pairs_030"] = mtm
        rows.append(d_new)
    sub_new = pd.DataFrame(rows)
    return ml.eval_slot_fast(sub_new, strat, cal, c300)

def main() -> None:
    pools, _, cal10, c300 = ml.load_enriched_pools_and_ledgers()
    pack20 = pickle.load(open(ml.W2B / "_cache_w2b.pkl", "rb"))

    # 1. Build SFC lookup for 10cm pools
    codes = sorted({c for st in ("1to2", "2to3", "3to4") for c in pools[st]["c6"].unique()})
    sfc = pq.read_table(ml.SIM / "data/feature_store/stock_flow_chip_pit.parquet",
                        columns=["date", "code6", "open", "close", "pre_close", "qfq_factor", "is_zt", "is_dt"],
                        filters=[("code6", "in", codes)]).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"]).drop_duplicates(["code6", "date"])
    sfc["ao"], sfc["ac"], sfc["apc"] = sfc["open"] * sfc["qfq_factor"], sfc["close"] * sfc["qfq_factor"], sfc["pre_close"] * sfc["qfq_factor"]
    sfc["ma5"] = sfc.groupby("code6")["ac"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    sfc_by_c = {c: (g["date"].to_numpy(), {d: i for i, d in enumerate(g["date"])}, g["ao"].to_numpy(float),
                    g["ac"].to_numpy(float), g["apc"].to_numpy(float), g["is_zt"].fillna(0).to_numpy(int),
                    g["is_dt"].fillna(0).to_numpy(int), g["ma5"].to_numpy(float)) for c, g in sfc.groupby("code6", sort=False)}

    print("=== PART 1: TRUE SINGLE-SLOT MTM FOR DIM 5 CONDITIONAL EXITS (10cm) ===")
    exit_res = []
    for st in ("1to2", "2to3", "3to4"):
        df = pools[st].copy().reset_index(drop=True)
        base = ml.eval_slot_fast(df, st, cal10, c300)
        masks = {
            "ALL_STOCKS": np.ones(len(df), bool),
            "TAPE_corr60_ge020": (df["tape_corr_60d"].fillna(-1) >= 0.20).to_numpy(),
            "L12_orthodox": (df["is_orthodox_union"].fillna(0) >= 1).to_numpy(),
            "L2_rk60_top10": (df["target_kpl_corr_rank_60d"].fillna(999) <= 10).to_numpy(),
        }
        for mn, mk in masks.items():
            for em in ("true_yang", "first_yin_ma5"):
                ev = _sim_cond_exit_1slot(df, mk, em, st, cal10, c300, sfc_by_c)
                pk = ev["_picked"]
                r_arr = pk["net_ret_080"].to_numpy(float) if not pk.empty else np.array([])
                st1 = round(float(np.prod(1.0 + np.sort(r_arr)[:-1])), 3) if len(r_arr) > 1 else 1.0
                b_arr = base["_picked"]["net_ret_080"].to_numpy(float)
                b_st1 = round(float(np.prod(1.0 + np.sort(b_arr)[:-1])), 3)
                rec = {"strat": st, "mask": mn, "exit": em, "b5Y": base["5Y"], "n5Y": ev["5Y"],
                       "b_st1": b_st1, "n_st1": st1, "b21": base["21_24"], "n21": ev["21_24"],
                       "b25": base["25"], "n25": ev["25"], "b26": base["26"], "n26": ev["26"],
                       "b_mdd": base["mdd"], "n_mdd": ev["mdd"], "n": ev["n"]}
                exit_res.append(rec)
    ed = pd.DataFrame(exit_res)
    print(ed.to_string(index=False))
    ed.to_csv(ml.OUT / "dim5_cond_exit_1slot_mtm.csv", index=False)

    # 2. Clean 000030-grade anti-fake (strictly NO sw_match_kpl dilution!)
    print("\n=== PART 2: CLEAN 000030-GRADE ANTI-FAKE (kpl_rk60>30 & corr<0.05 & mainop==0) ===")
    c030_rows = []
    for st in ("1to2", "2to3", "3to4", "20cm_L4", "20cm_L2"):
        df = pools[st].copy().reset_index(drop=True)
        base = ml.eval_slot_fast(df, st, cal10, c300, pack20)
        rk60 = df["target_kpl_corr_rank_60d"].fillna(999).to_numpy(float)
        rk20 = df["target_kpl_corr_rank_20d"].fillna(999).to_numpy(float)
        c60 = df["tape_corr_60d"].fillna(0.2).to_numpy(float)
        kc20 = df["kpl_ex_corr_20d"].fillna(0.2).to_numpy(float)
        mop = df["mainop_match_kpl"].fillna(0).to_numpy(float)
        cw90 = df["ir_neg_coldwater_90d"].fillna(0).to_numpy(float)
        psz = df["plate_sz"].fillna(-1).to_numpy(float) if "plate_sz" in df.columns else np.full(len(df), 5.0)
        tests = {
            "Clean000030_rk60gt30_c60lt005": ~((rk60 > 30) & (c60 < 0.05) & (mop == 0)),
            "Clean000030_rk20gt30_kc20lt0": ~((rk20 > 30) & (kc20 < 0.0) & (mop == 0)),
            "Clean000030_negCorr_lt0": ~(c60 < 0.0),
            "Clean000030_SurgeOnly_rk60gt30_c60lt010": ~((psz >= 5) & (rk60 > 30) & (c60 < 0.10) & (mop == 0)),
            "L2_pure_rk60_le10_or_c60ge020": (rk60 <= 10) | (c60 >= 0.20),
            "L2_pure_rk60_le5_20cmL2_focus": (rk60 <= 5),
            "AntiColdWater90_or_NegCorr": (cw90 == 0) & (c60 >= 0.0),
        }
        for tn, km in tests.items():
            ev = ml.eval_slot_fast(df.loc[km].copy(), st, cal10, c300, pack20)
            b_pk, v_pk = base["_picked"], ev["_picked"]
            bk = set(zip(b_pk["dt"], b_pk["c6"])) if not b_pk.empty else set()
            vk = set(zip(v_pk["dt"], v_pk["c6"])) if not v_pk.empty else set()
            dr = b_pk[b_pk.apply(lambda r: (r["dt"], r["c6"]) in (bk - vk), axis=1)] if not b_pk.empty else pd.DataFrame()
            c030_rows.append({"strat": st, "rule": tn, "b5Y": base["5Y"], "n5Y": ev["5Y"],
                              "r5Y": round(ev["5Y"]/max(base["5Y"],1e-6), 3),
                              "b21": base["21_24"], "n21": ev["21_24"], "b25": base["25"], "n25": ev["25"],
                              "b26": base["26"], "n26": ev["26"], "drop_n": len(dr),
                              "drop_avg": round(float(dr["net_ret_080"].mean()*100), 2) if not dr.empty else np.nan})
    cd = pd.DataFrame(c030_rows)
    print(cd[cd["drop_n"] > 0].to_string(index=False))
    cd.to_csv(ml.OUT / "clean_000030_antifake.csv", index=False)

if __name__ == "__main__":
    main()
