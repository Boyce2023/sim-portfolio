#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Red-team verification of Dim5 conditional exit: exact entry price parity, T0-ZT-only vs all, trade-by-trade diffs, & 20cm_L2 MTM."""
from __future__ import annotations
import pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mech_loader as ml  # noqa: E402

def _sim_clean_exit_1to2(df: pd.DataFrame, alt_mask: np.ndarray, mode: str, only_if_t0_zt: bool,
                         cal: list[str], c300: np.ndarray, sfc_by_c: dict) -> dict:
    """Strict parity check: ONLY override exit on T0-ZT (or all) authentic trades; verify entry parity & limit-down deferral."""
    rows = []
    for idx, r in df.iterrows():
        bd, c6 = str(r["dt"])[:10], str(r["c6"]).zfill(6)
        tup = sfc_by_c.get(c6)
        if (not bool(alt_mask[idx])) or tup is None or bd not in tup[1]:
            rows.append(r.to_dict())
            continue
        dts, d2i, ao, ac, apc, zt, dt_a, m5 = tup
        i0 = d2i[bd]
        if only_if_t0_zt and zt[i0] != 1:
            rows.append(r.to_dict())
            continue
        n = len(dts)
        buy_px = float(ao[i0])
        if mode == "true_yang_cap3":
            k = i0 + 1
            while k < n - 1 and (k - i0) < 3:
                if zt[k] == 1 or (ac[k] > ao[k] and ac[k] > apc[k]):
                    k += 1
                else:
                    break
        elif mode == "true_yang_cap5":
            k = i0 + 1
            while k < n - 1 and (k - i0) < 5:
                if zt[k] == 1 or (ac[k] > ao[k] and ac[k] > apc[k]):
                    k += 1
                else:
                    break
        elif mode == "first_yin_ma5":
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
        else:  # zt_ride_daily_close (control: does daily close vs 10:30/14:55 explain it?)
            k = i0 + 1
            while k < n - 1 and zt[k] == 1 and (k - i0) < 15:
                k += 1
        while k < n - 1 and dt_a[k] == 1:
            k += 1
        mtm, prev_px = [], buy_px
        for j in range(i0, k + 1):
            px = float(ac[j])
            mv = px / prev_px if prev_px > 0 else 1.0
            if j == k:
                mv *= 0.997
            mtm.append((str(dts[j]), float(mv)))
            prev_px = px
        d_new = r.to_dict()
        d_new.update({
            "exit_dt": str(dts[k]), "exit_hhmm": 1500, "exit_at_open": False,
            "net_ret_030": float((float(ac[k]) / buy_px) * 0.997 - 1.0),
            "net_ret_080": float((float(ac[k]) / buy_px) * 0.992 - 1.0),
            "mtm_pairs_030": mtm,
        })
        rows.append(d_new)
    return ml.eval_slot_fast(pd.DataFrame(rows), "1to2", cal, c300)

def main() -> None:
    pools, _, cal10, c300 = ml.load_enriched_pools_and_ledgers()
    df12 = pools["1to2"].copy().reset_index(drop=True)
    codes = sorted(df12["c6"].unique())
    sfc = pq.read_table(ml.SIM / "data/feature_store/stock_flow_chip_pit.parquet",
                        columns=["date", "code6", "open", "close", "pre_close", "qfq_factor", "is_zt", "is_dt"],
                        filters=[("code6", "in", codes)]).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"]).drop_duplicates(["code6", "date"])
    sfc["ao"], sfc["ac"], sfc["apc"] = sfc["open"]*sfc["qfq_factor"], sfc["close"]*sfc["qfq_factor"], sfc["pre_close"]*sfc["qfq_factor"]
    sfc["ma5"] = sfc.groupby("code6")["ac"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    sfc_by_c = {c: (g["date"].to_numpy(), {d: i for i, d in enumerate(g["date"])}, g["ao"].to_numpy(float),
                    g["ac"].to_numpy(float), g["apc"].to_numpy(float), g["is_zt"].fillna(0).to_numpy(int),
                    g["is_dt"].fillna(0).to_numpy(int), g["ma5"].to_numpy(float)) for c, g in sfc.groupby("code6", sort=False)}

    base = ml.eval_slot_fast(df12, "1to2", cal10, c300)
    b_pk = base["_picked"].set_index(["dt", "c6"])["net_ret_080"]
    print(f"BASE 1to2: 5Y={base['5Y']} (21-24={base['21_24']}, 25={base['25']}, 26={base['26']}, mdd={base['mdd']}, n={base['n']})")

    for label, mk in [
        ("ALL_CONTROL", np.ones(len(df12), bool)),
        ("TAPE_c60_ge020", (df12["tape_corr_60d"].fillna(-1) >= 0.20).to_numpy()),
        ("TAPE_c60_lt020_REVERSE", (df12["tape_corr_60d"].fillna(-1) < 0.20).to_numpy()),
        ("L2_rk60_le10", (df12["target_kpl_corr_rank_60d"].fillna(999) <= 10).to_numpy()),
    ]:
        for t0z in (True, False):
            for md in ("zt_ride_ctrl", "true_yang_cap3", "true_yang_cap5", "first_yin_ma5"):
                ev = _sim_clean_exit_1to2(df12, mk, md, t0z, cal10, c300, sfc_by_c)
                pk = ev["_picked"]
                # Count same-entry trade improvement rate
                v_pk = pk.set_index(["dt", "c6"])["net_ret_080"]
                common = b_pk.index.intersection(v_pk.index)
                diff = v_pk.loc[common] - b_pk.loc[common]
                chg = diff[diff.abs() > 1e-4]
                imp_pct = round(float((chg > 0).mean() * 100), 1) if len(chg) else 0.0
                r_arr = pk["net_ret_080"].to_numpy(float)
                st1 = round(float(np.prod(1.0 + np.sort(r_arr)[:-1])), 2) if len(r_arr) > 1 else 1.0
                print(f"{label:22s} t0z={str(t0z):5s} {md:14s} | 5Y={ev['5Y']:7.2f} st1={st1:6.2f} | 21={ev['21_24']:6.2f} 25={ev['25']:6.2f} 26={ev['26']:5.2f} | mdd={ev['mdd']:5.2f} n={ev['n']:2d} chg={len(chg):2d} imp={imp_pct:5.1f}%")

if __name__ == "__main__":
    main()
