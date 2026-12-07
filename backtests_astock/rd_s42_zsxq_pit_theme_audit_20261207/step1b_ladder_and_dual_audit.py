#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 1B: Strict PIT audit of astock2 ZSXQ theme upgrade on 4 ladder legs + s_high + s_duli_20cm."""
import pickle, sys
from pathlib import Path
import numpy as np, pandas as pd

DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR))
from _pit_zsxq_lib import ZsxqPitLookup  # noqa: E402

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
B1_PATH = ROOT / "sim-portfolio/backtests_astock/rd_s42_mainline_table2_ladder_audit_20261204/_cache/s42_pools_bundle.pkl"
S41_PATH = ROOT / "sim-portfolio/backtests_astock/rd_s41_11strat_collision_matrix_20261204/_cache/s41_11strat_datasets.pkl"


def eval_ladder_daily(df: pd.DataFrame, dt_col: str, sc_col: str, thr_col: str, ret_col: str, keep_mask: np.ndarray):
    sub = df[keep_mask & (df[sc_col] >= df[thr_col]) & df[ret_col].notna()].copy()
    if len(sub) == 0:
        return {"dev_n": 0, "dev_x30": 1.0, "dev_x80": 1.0, "dev_wr": 0.0, "dev_avg": 0.0,
                "oos_n": 0, "oos_x30": 1.0, "oos_x80": 1.0, "oos_wr": 0.0, "oos_avg": 0.0}
    picks = sub.sort_values([dt_col, sc_col], ascending=[True, False]).drop_duplicates(dt_col, keep="first")
    out = {}
    for tag, m in [("dev", picks[dt_col] < "2026-01-01"), ("oos", picks[dt_col] >= "2026-01-01")]:
        r = picks.loc[m, ret_col].astype(float).values
        out[f"{tag}_n"] = int(len(r))
        out[f"{tag}_x30"] = round(float(np.prod(1.0 + r)) if len(r) else 1.0, 3)
        out[f"{tag}_x80"] = round(float(np.prod(1.0 + r - 0.005)) if len(r) else 1.0, 3)
        out[f"{tag}_wr"] = round(float((r > 0).mean() * 100) if len(r) else 0.0, 1)
        out[f"{tag}_avg"] = round(float(r.mean() * 100) if len(r) else 0.0, 2)
    return out


def main():
    lut = ZsxqPitLookup()
    b1 = pickle.load(open(B1_PATH, "rb"))
    cal = [str(x)[:10] for x in b1["cal"]]
    p1k = pd.Series(np.cumprod(1.0 + np.nan_to_num(np.asarray(b1["c1k"], dtype=float))), index=cal)
    c1k_below_pit = (p1k < p1k.rolling(20).mean()).shift(1).fillna(False).to_dict()

    rows = []
    # 1) 1to2 (2025-02-14 .. 2026-12-03)
    d1 = b1["pools"]["1to2"]["df_5y"].copy()
    d1["dt_s"] = d1["buy_date"].astype(str).str[:10]
    d1["c6"] = d1["code"].astype(str).str.zfill(6)
    d1 = d1[(d1["dt_s"] >= "2025-02-14") & d1["sim_ok"].astype(bool)].reset_index(drop=True)
    d1 = lut.attach(d1, "dt_s", "c6")
    d1["c1k_below"] = d1["dt_s"].map(c1k_below_pit).fillna(False).astype(bool)
    # 1to2 base pass is is_pass_official (we emulate score delta relative to 304.8 when not vetoed)
    d1["base_sc"] = d1["v20_score"].astype(float)
    d1["thr_eff"] = np.where(d1["is_pass_official"].astype(bool), np.minimum(d1["base_sc"], 304.8), 304.8)
    bk1 = np.ones(len(d1), dtype=bool)
    # Only allow official-pass candidates or near-miss score delta
    for vname, sc_arr, km in [
        ("M0_Official", np.where(d1["is_pass_official"], d1["base_sc"], -999.0), bk1),
        ("V1_Filter_NoK3(PureYouzi)", np.where(d1["is_pass_official"], d1["base_sc"], -999.0), (d1["pit_k3_cnt"] == 0).values),
        ("V2_Filter_MustK3", np.where(d1["is_pass_official"], d1["base_sc"], -999.0), (d1["pit_k3_cnt"] >= 1).values),
        ("V3_Drop_OvK3_WhenWeak", np.where(d1["is_pass_official"], d1["base_sc"], -999.0), (~(d1["c1k_below"] & d1["pit_ov_k3_wide"])).values),
        ("V4_Drop_MultiTag5", np.where(d1["is_pass_official"], d1["base_sc"], -999.0), (d1["pit_k3_cnt"] < 5).values),
        ("V5_Boost_K3_+15(Refill)", d1["base_sc"].values + np.where(d1["pit_k3_cnt"] >= 1, 15.0, 0.0), bk1),
        ("V6_Boost_CrossUpg_+15", d1["base_sc"].values + np.where(d1["pit_cross_upgrade"], 15.0, 0.0), bk1),
    ]:
        d1["__sc"] = sc_arr
        st = eval_ladder_daily(d1, "dt_s", "__sc", "thr_eff", "net_ret", km)
        st.update({"leg": "1to2", "variant": vname})
        rows.append(st)
        print(f"1to2 | {vname:26s} | DEV:{st['dev_n']:2d}t WR{st['dev_wr']:5.1f}% avg{st['dev_avg']:+5.2f}% x30={st['dev_x30']:6.2f} | OOS:{st['oos_n']:2d}t WR{st['oos_wr']:5.1f}% avg{st['oos_avg']:+5.2f}% x30={st['oos_x30']:6.2f}")

    # 2) 2to3, 3to4, 4to5
    for k, delta in [("2to3", 5.0), ("3to4", 5.0), ("4to5", 5.0)]:
        dk = b1["pools"][k]["df_all"].copy()
        dk["dt_s"] = dk["dt"].astype(str).str[:10]
        dk["c6"] = dk["c6"].astype(str).str.zfill(6)
        dk = dk[(dk["dt_s"] >= "2025-02-14") & (~dk["is_untrig"].astype(bool))].reset_index(drop=True)
        dk = lut.attach(dk, "dt_s", "c6")
        dk["c1k_below"] = dk["dt_s"].map(c1k_below_pit).fillna(False).astype(bool)
        bm = dk["base_mask"].astype(bool).values
        sc0 = dk["score"].astype(float).values
        print(f"\n=== LADDER LEG: {k} (2025-02..2026-12 rows={len(dk)}) ===")
        for vname, sc_arr, km in [
            ("M0_S42_Base", sc0, bm),
            ("V1_Bonus_K3_+5(Refill)", sc0 + np.where(dk["pit_k3_cnt"] >= 1, delta, 0.0), bm),
            ("V2_Penalty_K3_-5", sc0 - np.where(dk["pit_k3_cnt"] >= 1, delta, 0.0), bm),
            ("V3_Bonus_CrossUpg_+5", sc0 + np.where(dk["pit_cross_upgrade"], delta, 0.0), bm),
            ("V4_Penalty_MultiTag5_-5", sc0 - np.where(dk["pit_k3_cnt"] >= 5, delta, 0.0), bm),
            ("V5_Filter_MustK3", sc0, bm & (dk["pit_k3_cnt"] >= 1).values),
            ("V6_Filter_NoK3", sc0, bm & (dk["pit_k3_cnt"] == 0).values),
            ("V7_Drop_OvK3_Weak", sc0, bm & (~(dk["c1k_below"] & dk["pit_ov_k3_wide"])).values),
            ("V8_Drop_OvK5_Weak", sc0, bm & (~(dk["c1k_below"] & dk["pit_ov_k5_narrow"])).values),
        ]:
            dk["__sc"] = sc_arr
            st = eval_ladder_daily(dk, "dt_s", "__sc", "thr_eff", "net_ret_030", km)
            st.update({"leg": k, "variant": vname})
            rows.append(st)
            print(f"  {vname:24s} | DEV:{st['dev_n']:2d}t WR{st['dev_wr']:5.1f}% avg{st['dev_avg']:+5.2f}% x30={st['dev_x30']:6.2f} | OOS:{st['oos_n']:2d}t WR{st['oos_wr']:5.1f}% avg{st['oos_avg']:+5.2f}% x30={st['oos_x30']:6.2f}")

    # 3) s_high & s_duli_20cm trade slice audit from s41_11strat_datasets.pkl
    if S41_PATH.exists():
        b41 = pickle.load(open(S41_PATH, "rb"))
        print("\n=== S41 EXTRA LEGS (s_high / s_duli_20cm / s_5ban) PIT SLICE ===")
        for key in ["s_high", "high", "duli_20cm", "s_duli_20cm", "s_5ban", "duli_5b"]:
            for parent_k, v in b41.items():
                if isinstance(v, dict) and key in v and isinstance(v[key], pd.DataFrame):
                    dfx = v[key].copy()
                    dc = "buy_date" if "buy_date" in dfx.columns else ("dt" if "dt" in dfx.columns else None)
                    cc = "c6" if "c6" in dfx.columns else ("code" if "code" in dfx.columns else None)
                    rc = "net_ret_030" if "net_ret_030" in dfx.columns else ("net_ret" if "net_ret" in dfx.columns else ("ret" if "ret" in dfx.columns else None))
                    if dc and cc and rc:
                        dfx["dt_s"] = dfx[dc].astype(str).str[:10]
                        dfx = dfx[dfx["dt_s"] >= "2025-02-14"].reset_index(drop=True)
                        if len(dfx) == 0: continue
                        dfx = lut.attach(dfx, "dt_s", cc)
                        for sub_lbl, mask in [("ALL", np.ones(len(dfx), bool)), ("K3>=1", dfx["pit_k3_cnt"]>=1), ("K3==0", dfx["pit_k3_cnt"]==0), ("OvK3Wide", dfx["pit_ov_k3_wide"])]:
                            r = dfx.loc[mask, rc].dropna().astype(float)
                            if len(r):
                                print(f"  {key:12s}[{sub_lbl:8s}]: N={len(r):2d} WR={(r>0).mean()*100:5.1f}% avg={r.mean()*100:+6.2f}% x30={np.prod(1+r):6.2f}")

    pd.DataFrame(rows).to_csv(DIR / "part2_ladder_showdown.csv", index=False)


if __name__ == "__main__":
    main()
