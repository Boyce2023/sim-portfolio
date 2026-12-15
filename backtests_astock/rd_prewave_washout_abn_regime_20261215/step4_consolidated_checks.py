#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_consolidated_checks.py — Save consolidated microstructure, mechanism, D1/D2/D3 & S4/C3 tables."""
from __future__ import annotations

import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

CUR = os.path.dirname(os.path.abspath(__file__))
if CUR not in sys.path:
    sys.path.insert(0, CUR)
import lib_abn_fast as lib


def main() -> None:
    P = lib.OUT_DIR
    w = pd.read_parquet(P / "waves_events.parquet")
    adf = pd.read_parquet(P / "near_abn_events.parquet")
    _, c300, d2prev = lib.load_indices()

    # 1) Microstructure evolution
    w10 = w[w["is_10cm"] & (w["len"] >= 3)].copy()
    w10["yr_seg"] = np.where(
        w10["start_date"] >= "2026-10-01", "2026_Q4",
        np.where(w10["start_date"] >= "2026-01-01", "2026_Q1_3", w10["start_date"].str[:4]),
    )
    ms_df = w10[w10["wave_class"].isin(["PreWave_1_8d", "Clean_FlatBase"])].groupby(["yr_seg", "wave_class"], as_index=False).agg(
        n=("len", "count"), len_avg=("len", "mean"), first_yz=("first_yizi", "mean"),
        amt_med=("start_amt_yi", "median"), gap_med=("gap_days", "median"),
        wash_ret_med=("wash_ret_net", "median"), pw_gain_med=("prewave_gain_net", "median"),
        pb_pct=("wash_pullback_close", "mean"),
    )
    ms_df.to_csv(P / "part1_microstructure.csv", index=False)

    # 2) PreWave 5B residual gain mechanism
    w5 = w[w["is_10cm"] & (w["len"] >= 5) & (w["wave_class"] == "PreWave_1_8d")].copy()
    w5["pw_gain_bkt"] = pd.cut(w5["prewave_gain_net"], [-1.0, 0.0, 0.08, 10.0], labels=["Ret<=0%", "Ret_0_8%", "Ret>8%"])
    mech_rows = []
    for bkt, g in w5.groupby("pw_gain_bkt", observed=False):
        sp = g["sp10_b5"].to_numpy(float)
        ct = g["cum_trig10_b5"].to_numpy(bool)
        eff = np.where(ct & (sp > 0), 0.0, sp)
        mech_rows.append({
            "pw_gain_bkt": str(bkt), "n": int(len(g)),
            "eff_sp10_med%": round(float(np.median(eff)), 2),
            "hit_or_1b10%": round(float((ct | (sp <= 10.0)).mean() * 100), 1),
            "hit_or_near12%": round(float((ct | (sp <= 12.0)).mean() * 100), 1),
        })
    pd.DataFrame(mech_rows).to_csv(P / "part2_prewave_gain_mechanism.csv", index=False)

    # 3) Streak & liquidity controls on ZT_Near12_CleanReg + 20cm summary
    all_amt = pq.read_table(lib.SFC_PQ, columns=["date", "mkt", "amt_yi"]).to_pandas()
    all_amt["date"] = all_amt["date"].astype(str).str[:10]
    mkt_amt = all_amt[all_amt["mkt"].isin(["SH10", "SZ10", "20cm"])].groupby("date")["amt_yi"].sum().to_dict()

    a10 = adf[adf["is_10cm"] & adf["is_zt"] & (adf["sp10"] > 0) & (adf["sp10"] <= 12.0)].copy()
    a10["clean_reg"] = (~a10["zdjk"]) & (a10["reg_letter"] == 0) & (a10["sp30"] > 18.0)
    a10["mkt_13t"] = a10["sig_date"].map(mkt_amt).fillna(0) >= 13000.0
    a10["liq8"] = a10["t1_amt_yi"] >= 8.0
    ctrl_rows = []
    for cname, cm in [
        ("HighLiq8_Mkt13T", a10["clean_reg"] & a10["mkt_13t"] & a10["liq8"]),
        ("Streak_le5_ALL", a10["clean_reg"] & (a10["streak"] <= 5)),
        ("Streak_ge6_ALL", a10["clean_reg"] & (a10["streak"] >= 6)),
        ("Streak_le5_25_26", a10["clean_reg"] & (a10["streak"] <= 5) & (a10["sig_date"] >= "2025-01-01")),
        ("Streak_ge6_25_26", a10["clean_reg"] & (a10["streak"] >= 6) & (a10["sig_date"] >= "2025-01-01")),
    ]:
        for wc in ("PreWave_1_8d", "Clean_FlatBase"):
            s = a10[cm & (a10["wave_class"] == wc)]
            if s.empty:
                continue
            ctrl_rows.append({
                "slice": cname, "wave_class": wc, "n": int(len(s)),
                "t1_zt%": round(float(s["t1_zt"].dropna().mean() * 100), 1),
                "dd5_fromT_le15%": round(float((s["dd5_from_t_c"].dropna() <= -0.15).mean() * 100), 1),
                "rezt_2_10%": round(float(s["pause_t1_then_rezt"].dropna().mean() * 100), 1),
                "new_high_2_10%": round(float(s["new_high_2_10"].dropna().mean() * 100), 1),
                "T+1_avg%": round(float(s["fwd_c_1d"].dropna().mean() * 100), 2),
                "T+3_avg%": round(float(s["fwd_c_3d"].dropna().mean() * 100), 2),
                "T+5_avg%": round(float(s["fwd_c_5d"].dropna().mean() * 100), 2),
                "T+10_avg%": round(float(s["fwd_c_10d"].dropna().mean() * 100), 2),
            })
    pd.DataFrame(ctrl_rows).to_csv(P / "part3b_streak_and_liq_controls.csv", index=False)
    print("[step4] Saved microstructure, mechanism, and control CSVs.")
    build_pause_variants_d15()


def build_pause_variants_d15() -> None:
    P = lib.OUT_DIR
    adf = pd.read_parquet(P / "near_abn_events.parquet")
    _, c300, d2prev = lib.load_indices()
    all_amt = pq.read_table(lib.SFC_PQ, columns=["date", "mkt", "amt_yi"]).to_pandas()
    all_amt["date"] = all_amt["date"].astype(str).str[:10]
    mkt_amt = all_amt[all_amt["mkt"].isin(["SH10", "SZ10", "20cm"])].groupby("date")["amt_yi"].sum().to_dict()

    a10 = adf[adf["is_10cm"] & adf["is_zt"] & (adf["sp10"] > 0) & (adf["sp10"] <= 12.0)].copy()
    a10["clean_reg"] = (~a10["zdjk"]) & (a10["reg_letter"] == 0) & (a10["sp30"] > 18.0)
    codes = set(a10["code6"].unique())
    df = pq.read_table(
        lib.SFC_PQ,
        columns=["date", "code6", "mkt", "is_st", "open", "close", "adj_close", "ret", "open_ret", "amt_yi", "turn_pct", "real_free_mcap_yi", "is_zt", "is_yizi", "is_dt"],
        filters=[("code6", "in", list(codes))],
    ).to_pandas()
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df[df["mkt"].isin(["SH10", "SZ10"])].drop_duplicates(["code6", "date"]).sort_values(["code6", "date"], kind="mergesort")
    by_c = {}
    for c6, g in df.groupby("code6", sort=False):
        dts = g["date"].tolist(); cl = g["close"].to_numpy(float); ac = g["adj_close"].to_numpy(float); op = g["open"].to_numpy(float)
        by_c[c6] = {
            "dts": dts, "d2i": {d: i for i, d in enumerate(dts)},
            "is_st": g["is_st"].fillna(False).to_numpy(bool), "is_zt": g["is_zt"].fillna(False).to_numpy(bool),
            "is_yz": g["is_yizi"].fillna(False).to_numpy(bool), "is_dt": g["is_dt"].fillna(False).to_numpy(bool),
            "ac": ac, "ao": ac * (op / np.maximum(cl, 1e-9)),
            "ret": g["ret"].fillna(0.0).to_numpy(float), "op_r": g["open_ret"].fillna(0.0).to_numpy(float),
            "amt": g["amt_yi"].to_numpy(float),
        }

    recs = []
    for r in a10[a10["clean_reg"]].itertuples(index=False):
        dc = by_c.get(r.code6)
        if not dc or r.sig_date not in dc["d2i"]:
            continue
        t = dc["d2i"][r.sig_date]
        n = len(dc["dts"])
        if t + 3 >= n:
            continue
        base_meta = {
            "code6": r.code6, "wave_class": r.wave_class, "bind_slide_days": r.bind_slide_days,
            "win_release_3d": r.win_release_3d,
        }
        if (not dc["is_st"][t + 1]) and (not (dc["is_yz"][t + 1] and dc["is_zt"][t + 1])) and dc["op_r"][t + 1] < 0.095:
            ex = lib.exit_after_entry(dc["is_zt"], dc["is_yz"], dc["is_dt"], dc["ac"], dc["ao"], dc["dts"], t + 1, False, "simple2")
            if ex["resolved"]:
                recs.append({"strat": "T1Open_Buyable_Simple2", "buy_date": dc["dts"][t + 1], "sig_date": r.sig_date, "t1_amt_yi": r.t1_amt_yi, "exit_date": ex["exit_date"], "exit_open": ex["exit_open"], "net_ret_80": ex["net_ret_80"], "net_ret_30": ex["net_ret_30"], **base_meta})
        if (not dc["is_st"][t + 1]) and (not dc["is_zt"][t + 1]) and (not dc["is_dt"][t + 1]) and dc["ret"][t + 1] > -0.07:
            for md in ("simple2", "hold2"):
                ex = lib.exit_after_entry(dc["is_zt"], dc["is_yz"], dc["is_dt"], dc["ac"], dc["ao"], dc["dts"], t + 1, True, md)
                if ex["resolved"]:
                    recs.append({"strat": f"D1Tail_AnyVol_{md}", "buy_date": dc["dts"][t + 1], "sig_date": dc["dts"][t + 1], "t1_amt_yi": dc["amt"][t + 1], "exit_date": ex["exit_date"], "exit_open": ex["exit_open"], "net_ret_80": ex["net_ret_80"], "net_ret_30": ex["net_ret_30"], **base_meta})
        if (not dc["is_st"][t + 1]) and (not dc["is_zt"][t + 1]) and (not dc["is_st"][t + 2]) and (not dc["is_zt"][t + 2]) and (not dc["is_dt"][t + 2]) and dc["amt"][t + 2] < dc["amt"][t + 1] and dc["ret"][t + 2] > -0.07:
            for md in ("simple2", "hold2"):
                ex = lib.exit_after_entry(dc["is_zt"], dc["is_yz"], dc["is_dt"], dc["ac"], dc["ao"], dc["dts"], t + 2, True, md)
                if ex["resolved"]:
                    recs.append({"strat": f"D2Tail_Shrink_{md}", "buy_date": dc["dts"][t + 2], "sig_date": dc["dts"][t + 2], "t1_amt_yi": dc["amt"][t + 2], "exit_date": ex["exit_date"], "exit_open": ex["exit_open"], "net_ret_80": ex["net_ret_80"], "net_ret_30": ex["net_ret_30"], **base_meta})
            if (not dc["is_st"][t + 3]) and (not (dc["is_yz"][t + 3] and dc["is_zt"][t + 3])) and (-0.04 <= dc["op_r"][t + 3] <= 0.02):
                ex = lib.exit_after_entry(dc["is_zt"], dc["is_yz"], dc["is_dt"], dc["ac"], dc["ao"], dc["dts"], t + 3, False, "simple2")
                if ex["resolved"]:
                    recs.append({"strat": "D3Open_AfterD2Shrink_simple2", "buy_date": dc["dts"][t + 3], "sig_date": dc["dts"][t + 2], "t1_amt_yi": dc["amt"][t + 2], "exit_date": ex["exit_date"], "exit_open": ex["exit_open"], "net_ret_80": ex["net_ret_80"], "net_ret_30": ex["net_ret_30"], **base_meta})

    rdf = pd.DataFrame(recs)
    rows = []
    for st in sorted(rdf["strat"].unique()):
        sub = rdf[rdf["strat"] == st]
        for ep, em in [("ALL_21_26", pd.Series(True, index=sub.index)), ("P1_21_24", sub["buy_date"] < "2025-01-01"), ("P2_25_26", sub["buy_date"] >= "2025-01-01"), ("Y2025", (sub["buy_date"] >= "2025-01-01") & (sub["buy_date"] <= "2025-12-31")), ("Y2026", sub["buy_date"] >= "2026-01-01")]:
            for sp, sm in [("All", pd.Series(True, index=sub.index)), ("PreWave", sub["wave_class"] == "PreWave_1_8d"), ("FlatBase", sub["wave_class"] == "Clean_FlatBase"), ("Rel>=12", sub["win_release_3d"] >= 12.0), ("Rel<8", sub["win_release_3d"] < 8.0), ("Slide<=3", sub["bind_slide_days"] <= 3), ("Slide>=4", sub["bind_slide_days"] >= 4)]:
                s = sub[em & sm].drop_duplicates(["buy_date", "code6"])
                if len(s) < 3:
                    continue
                rows.append({"strat": st, "epoch": ep, "split": sp, **lib.d15_eval_full(s, c300, d2prev, f"{st}|{ep}|{sp}")})
    pd.DataFrame(rows).to_csv(P / "part3c_pause_variants_d15.csv", index=False)
    print(f"[step4] Saved part3c_pause_variants_d15.csv ({len(rows)} rows).")


if __name__ == "__main__":
    main()
