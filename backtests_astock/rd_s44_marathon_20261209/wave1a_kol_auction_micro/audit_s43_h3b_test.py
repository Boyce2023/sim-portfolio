#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""audit_s43_h3b_test.py — Exact S4.3 single-slot test for H3b (Boom on s_1to2/s_3to4) & H2a (Wave2DT priority)."""
from __future__ import annotations
import os, pickle, sys, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
SIM = OUT_DIR.parent.parent.parent
C_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
ATT_DIR = SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
for p in (SIM / "scripts", C_DIR, YF_DIR, ATT_DIR, OUT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _yf_data_lib as ydl  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
import step4_layer3_merged_s42_and_stress as s4  # noqa: E402
import step5_forward_mirror_daybyday_c2 as s5  # noqa: E402
from audit_s43_wave1a import summarize_period  # noqa: E402


def attach_boom_and_wave(d30: pd.DataFrame, d80: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    codes = set(d80["code6"].astype(str).str.zfill(6).unique()) | set(d30["code6"].astype(str).str.zfill(6).unique())
    sfc = pq.read_table(SFC_PQ, columns=["date", "code6", "amt_yi", "open_ret"]).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc = sfc[sfc["code6"].isin(codes)].sort_values(["code6", "date"]).reset_index(drop=True)
    g = sfc.groupby("code6", sort=False)
    sfc["t1_amt"] = g["amt_yi"].shift(1)
    m19 = g["amt_yi"].rolling(19, min_periods=1).max().to_numpy()
    sfc["t1_hi20"] = (sfc["t1_amt"] > pd.Series(m19, index=sfc.index).shift(2)).fillna(False)
    m5 = g["amt_yi"].rolling(5, min_periods=1).mean().to_numpy()
    sfc["t1_ar5"] = sfc["t1_amt"] / pd.Series(m5, index=sfc.index).shift(2).clip(lower=1e-4)
    sfc["boom"] = sfc["t1_hi20"] | (sfc["t1_ar5"] >= 2.0)
    sfc["rzq16"] = sfc["open_ret"].between(0.01, 0.06)
    sfc_m = sfc[["date", "code6", "boom", "rzq16"]].rename(columns={"date": "bd", "code6": "c6"})
    dm = pd.read_csv(OUT_DIR / "h2a_daily_dt_regime_5y.csv").rename(columns={"date": "bd"})[["bd", "t1_wave2_dt"]]

    out = []
    for df_x in (d30, d80):
        x = df_x.copy()
        x["bd"] = x["buy_date"].astype(str).str[:10]
        x["c6"] = x["code6"].astype(str).str.zfill(6)
        x = x.merge(sfc_m, on=["bd", "c6"], how="left")
        x = x.merge(dm, on="bd", how="left")
        x["boom"] = x["boom"].fillna(False).astype(bool)
        x["rzq16"] = x["rzq16"].fillna(False).astype(bool)
        x["t1_wave2_dt"] = x["t1_wave2_dt"].fillna(False).astype(bool)
        out.append(x)
    return out[0], out[1]


def main() -> None:
    t0 = time.time()
    assets = ydl.load_all_assets()
    bundle = pickle.load(open(C_DIR / "_cache/s41_11strat_datasets.pkl", "rb"))
    cal_full = [str(d)[:10] for d in assets["cal_full"]]
    prev_m = {cal_full[i]: cal_full[i - 1] for i in range(1, len(cal_full))}
    d30 = s5.apply_live_c2(s5.attach_live_helper_daybyday(bundle["df30_9"], prev_m), 8.0)
    d80 = s5.apply_live_c2(s5.attach_live_helper_daybyday(bundle["df80_9"], prev_m), 8.0)
    d30, d80 = attach_boom_and_wave(d30, d80)

    base_fn = s2b.make_custom_rank_key(s4.S42_PRIO, "s4_default", None)

    def make_boost_rank_fn(boost_s12_boom: bool = False, boost_wave2_10cm: bool = False):
        def _fn(r, dt="", m=None):
            k = list(base_fn(r, dt, m))
            if boost_s12_boom and r.get("sid") == "s_1to2" and (not bool(r.get("is_untrig", False))) and bool(r.get("boom", False)):
                k[2] = 1.5  # promote above s_high/s_2to3/s_4to5 inside grp=0
            if boost_wave2_10cm and r.get("sid") in ("s_1to2", "s_2to3", "s_3to4", "s_4to5") and (not bool(r.get("is_untrig", False))) and bool(r.get("t1_wave2_dt", False)):
                k[1] = 0
                k[2] = min(k[2], 1.5)
            return tuple(k)
        return _fn

    def mod_s12_boom_sc(x):
        y = x.copy()
        m = (y["sid"] == "s_1to2") & (~y["is_untrig"].astype(bool)) & y["boom"]
        y.loc[m, "score"] = y.loc[m, "score"] + 50.0
        return y

    def mod_s34_veto_noboom(x):
        return x[~((x["sid"] == "s_3to4") & (~x["boom"]))].reset_index(drop=True)

    def mod_s34_boom_sc(x):
        y = x.copy()
        m = (y["sid"] == "s_3to4") & y["boom"]
        y.loc[m, "score"] = y.loc[m, "score"] + 20.0
        return y

    rows = []
    for tag, mfn, rfn in [
        ("BASE_S43_LIVE", lambda x: x, base_fn),
        ("s1to2_Boom_+50sc", mod_s12_boom_sc, base_fn),
        ("s1to2_Boom_Prio1.5", mod_s12_boom_sc, make_boost_rank_fn(boost_s12_boom=True)),
        ("s3to4_Boom_+20sc", mod_s34_boom_sc, base_fn),
        ("s3to4_VetoNoBoom", mod_s34_veto_noboom, base_fn),
        ("Wave2DT_10cm_Prio1.5", lambda x: x, make_boost_rank_fn(boost_wave2_10cm=True)),
    ]:
        x30, x80 = mfn(d30), mfn(d80)
        r30_2, r80_2 = s2b.run_9strat_slot_sim(assets, x30, x80, rfn, lo_dt="2025-01-02", hi_dt="2026-12-03")
        s25 = summarize_period(r30_2, r80_2, "2025-01-02", "2025-12-31")
        s26 = summarize_period(r30_2, r80_2, "2026-01-01", "2026-12-03")
        sf2 = summarize_period(r30_2, r80_2, "2025-01-02", "2026-12-03")
        r30_5, r80_5 = s2b.run_9strat_slot_sim(assets, x30, x80, rfn, lo_dt="2021-11-19", hi_dt="2026-12-03")
        s21_24 = summarize_period(r30_5, r80_5, "2021-11-19", "2024-12-31")
        sf5 = summarize_period(r30_5, r80_5, "2021-11-19", "2026-12-03")
        rows.append({
            "case": tag, "21_24_x80": s21_24["x80"], "25_x80": s25["x80"], "26_x80": s26["x80"],
            "26_ex3": s26["ex3_80"], "2Y_x80": sf2["x80"], "2Y_cal": sf2["cal80"], "5Y_x80": sf5["x80"], "5Y_cal": sf5["cal80"],
        })
    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_DIR / "h3b_s43_merged_test.csv", index=False)
    print(out_df.to_string(index=False))
    print(f"[S43_H3B] Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
