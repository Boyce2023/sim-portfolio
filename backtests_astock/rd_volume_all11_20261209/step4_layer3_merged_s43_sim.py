#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_layer3_merged_s43_sim.py — Exact S4.3 merged 9-strat single-slot test of 4-class volume rules vs pre-C2 & S4.3 live baselines."""
from __future__ import annotations
import os, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
ATT_DIR = SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209"
C_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
for p in (SIM / "scripts", C_DIR, YF_DIR, ATT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _yf_data_lib as ydl  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
import step4_layer3_merged_s42_and_stress as s4  # noqa: E402
import step5_forward_mirror_daybyday_c2 as s5  # noqa: E402


def attach_volume(df_in: pd.DataFrame, vol_df: pd.DataFrame) -> pd.DataFrame:
    d = df_in.copy()
    d["buy_date"] = d["buy_date"].astype(str).str[:10]
    d["code6"] = d["code6"].astype(str).str.zfill(6)
    cols = ["strategy", "buy_date", "code6", "amt_yi", "amt_mkt_bps", "real_turn", "turn_pct",
            "amt_ratio_20d", "amt_ratio_5d_ex", "amt_ratio_1d"]
    vm = vol_df[cols].drop_duplicates(["strategy", "buy_date", "code6"])
    m = d.merge(vm, left_on=["sid", "buy_date", "code6"], right_on=["strategy", "buy_date", "code6"], how="left", suffixes=("", "_v"))
    return m.drop(columns=["strategy_v"], errors="ignore")


def apply_vol_rule(df: pd.DataFrame, vid: str) -> pd.DataFrame:
    d = df.copy()
    if vid in ("BASE_PRE_C2", "BASE_S43_LIVE"):
        return d
    st = d["sid"].astype(str).to_numpy()
    sc = d["score"].astype(float).to_numpy(copy=True)
    amt = d["amt_yi"].fillna(999.0).to_numpy(float)
    rturn = d["real_turn"].fillna(999.0).to_numpy(float)
    r20 = d["amt_ratio_20d"].fillna(1.5).to_numpy(float)
    r1d = d["amt_ratio_1d"].fillna(1.5).to_numpy(float)
    keep = np.ones(len(d), dtype=bool)

    if vid == "1to2_amt_lt1.5": keep &= ~((st == "s_1to2") & (amt < 1.5))
    elif vid == "1to2_amt_lt2.0": keep &= ~((st == "s_1to2") & (amt < 2.0))
    elif vid == "1to2_amt_lt2.5": keep &= ~((st == "s_1to2") & (amt < 2.5))
    elif vid == "1to2_r1d_lt1.0": keep &= ~((st == "s_1to2") & (r1d < 1.0))
    elif vid == "1to2_r20_lt0.8": keep &= ~((st == "s_1to2") & (r20 < 0.8))
    elif vid == "3to4_rturn_lt20": keep &= ~((st == "s_3to4") & (rturn < 20.0))
    elif vid == "3to4_rturn_lt25": keep &= ~((st == "s_3to4") & (rturn < 25.0))
    elif vid == "3to4_rturn_lt30": keep &= ~((st == "s_3to4") & (rturn < 30.0))
    elif vid == "3to4_rturn_lt25_PEN": sc[(st == "s_3to4") & (rturn < 25.0)] -= 8.0
    elif vid == "L1_r20_ge1.8": keep &= ~((st == "s_20cm_l1_lowopen") & (r20 >= 1.8))
    elif vid == "L1_r20_ge2.0": keep &= ~((st == "s_20cm_l1_lowopen") & (r20 >= 2.0))
    elif vid == "L1_r20_ge2.5": keep &= ~((st == "s_20cm_l1_lowopen") & (r20 >= 2.5))
    elif vid == "L1_r20_ge3.0": keep &= ~((st == "s_20cm_l1_lowopen") & (r20 >= 3.0))
    elif vid == "L1_rturn_ge40": keep &= ~((st == "s_20cm_l1_lowopen") & (d["real_turn"].fillna(0).to_numpy(float) >= 40.0))
    elif vid == "L2_rturn_ge45": keep &= ~((st == "s_20cm_l2_inst") & (d["real_turn"].fillna(0).to_numpy(float) >= 45.0))
    elif vid == "L2_rturn_ge50": keep &= ~((st == "s_20cm_l2_inst") & (d["real_turn"].fillna(0).to_numpy(float) >= 50.0))
    elif vid == "L2_rturn_ge50_PEN": sc[(st == "s_20cm_l2_inst") & (d["real_turn"].fillna(0).to_numpy(float) >= 50.0)] = np.maximum(70.01, sc[(st == "s_20cm_l2_inst") & (d["real_turn"].fillna(0).to_numpy(float) >= 50.0)] - 6.0)
    elif vid == "L2_r20_ge3.0": keep &= ~((st == "s_20cm_l2_inst") & (r20 >= 3.0))
    elif vid == "L2_r20_ge3.5": keep &= ~((st == "s_20cm_l2_inst") & (r20 >= 3.5))
    elif vid == "L4_r20_ge5.0": keep &= ~((st == "s_20cm_l4_v11") & (r20 >= 5.0))
    elif vid == "high_amt_lt15": keep &= ~((st == "s_high") & (amt < 15.0))
    elif vid == "COMBO_1to2_amt2_L1_r20_2":
        keep &= ~((st == "s_1to2") & (amt < 2.0))
        keep &= ~((st == "s_20cm_l1_lowopen") & (r20 >= 2.0))
    elif vid == "COMBO_1to2_amt2_3to4_rt25_L1_r20_2":
        keep &= ~((st == "s_1to2") & (amt < 2.0))
        keep &= ~((st == "s_3to4") & (rturn < 25.0))
        keep &= ~((st == "s_20cm_l1_lowopen") & (r20 >= 2.0))
    elif vid == "COMBO_ALL4_1to2_3to4_L1_L2":
        keep &= ~((st == "s_1to2") & (amt < 2.0))
        keep &= ~((st == "s_3to4") & (rturn < 25.0))
        keep &= ~((st == "s_20cm_l1_lowopen") & (r20 >= 2.0))
        keep &= ~((st == "s_20cm_l2_inst") & (d["real_turn"].fillna(0).to_numpy(float) >= 50.0))
    d["score"] = sc
    return d[keep].reset_index(drop=True)


def main() -> None:
    t0 = time.time()
    assets = ydl.load_all_assets()
    bundle = pickle.load(open(C_DIR / "_cache/s41_11strat_datasets.pkl", "rb"))
    vol_df = pd.read_parquet(OUT_DIR / "unified_all11_volume_pit.parquet")
    cal_full = [str(d)[:10] for d in assets["cal_full"]]
    prev_m = {cal_full[i]: cal_full[i - 1] for i in range(1, len(cal_full))}

    df30_raw = attach_volume(s5.attach_live_helper_daybyday(bundle["df30_9"], prev_m), vol_df)
    df80_raw = attach_volume(s5.attach_live_helper_daybyday(bundle["df80_9"], prev_m), vol_df)
    df30_s43 = s5.apply_live_c2(df30_raw, 8.0)
    df80_s43 = s5.apply_live_c2(df80_raw, 8.0)
    rank_fn = s2b.make_custom_rank_key(s4.S42_PRIO, "s4_default", None)

    vids = [
        "BASE_PRE_C2", "BASE_S43_LIVE",
        "1to2_amt_lt1.5", "1to2_amt_lt2.0", "1to2_amt_lt2.5", "1to2_r1d_lt1.0", "1to2_r20_lt0.8",
        "3to4_rturn_lt20", "3to4_rturn_lt25", "3to4_rturn_lt30", "3to4_rturn_lt25_PEN",
        "L1_r20_ge1.8", "L1_r20_ge2.0", "L1_r20_ge2.5", "L1_r20_ge3.0", "L1_rturn_ge40",
        "L2_rturn_ge45", "L2_rturn_ge50", "L2_rturn_ge50_PEN", "L2_r20_ge3.0", "L2_r20_ge3.5",
        "L4_r20_ge5.0", "high_amt_lt15",
        "COMBO_1to2_amt2_L1_r20_2", "COMBO_1to2_amt2_3to4_rt25_L1_r20_2", "COMBO_ALL4_1to2_3to4_L1_L2",
    ]
    rows, sim_cache = [], {}
    print("=== LAYER 3: S4.3 纯单仓合盘检验 (2025-01-02..2026-12-03 | 30bps & 80bps) ===")
    for vid in vids:
        src30 = df30_raw if vid == "BASE_PRE_C2" else df30_s43
        src80 = df80_raw if vid == "BASE_PRE_C2" else df80_s43
        a, b = s2b.run_9strat_slot_sim(assets, apply_vol_rule(src30, vid), apply_vol_rule(src80, vid), rank_fn, lo_dt="2025-01-02", hi_dt="2026-12-03")
        sim_cache[vid] = (a, b)
        s25 = s4.summarize_sim(a, b, "2025-01-02", "2025-12-31")
        s26 = s4.summarize_sim(a, b, "2026-01-01", "2026-12-03")
        sf = s4.summarize_sim(a, b, "2025-01-02", "2026-12-03")
        s25_80 = s4.summarize_sim(b, b, "2025-01-02", "2025-12-31")
        s26_80 = s4.summarize_sim(b, b, "2026-01-01", "2026-12-03")
        sf_80 = s4.summarize_sim(b, b, "2025-01-02", "2026-12-03")
        rows.append({
            "vid": vid,
            "d25_n": s25["n"], "d25_x30": s25["x30"], "d25_x80": s25["x80"], "d25_ex3_80": s25_80["ex3"], "d25_mdd": s25["mdd"], "d25_wr": s25["wr"],
            "o26_n": s26["n"], "o26_x30": s26["x30"], "o26_x80": s26["x80"], "o26_ex3_30": s26["ex3"], "o26_ex3_80": s26_80["ex3"], "o26_mdd": s26["mdd"], "o26_wr": s26["wr"],
            "f2y_n": sf["n"], "f2y_x30": sf["x30"], "f2y_x80": sf["x80"], "f2y_ex3_80": sf_80["ex3"], "f2y_mdd": sf["mdd"], "f2y_cal": sf["cal"], "f2y_wr": sf["wr"],
        })
        print(f"  {vid:32s} | 25({s25['n']:2d}): {s25['x30']:6.2f}x/{s25['x80']:6.2f}x(mdd{s25['mdd']:5.1f}%) | "
              f"26({s26['n']:2d}): {s26['x30']:6.2f}x/{s26['x80']:6.2f}x(ex3_80={s26_80['ex3']:5.2f}x mdd{s26['mdd']:5.1f}% wr{s26['wr']:4.1f}%) | "
              f"2Y_80={sf['x80']:8.1f}x ex3_80={sf_80['ex3']:6.1f}x cal={sf['cal']:5.1f}")
    pd.DataFrame(rows).to_csv(OUT_DIR / "layer3_s43_merged_volume_results.csv", index=False)

    # Trade diffs vs BASE_S43_LIVE for key candidates
    bk = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in sim_cache["BASE_S43_LIVE"][0]["tdf"].itertuples(index=False)}
    diff_rows = []
    for vid in ("1to2_amt_lt2.0", "1to2_r1d_lt1.0", "3to4_rturn_lt25", "L1_r20_ge2.0", "L2_rturn_ge50", "COMBO_1to2_amt2_L1_r20_2"):
        ck = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in sim_cache[vid][0]["tdf"].itertuples(index=False)}
        dr, ad = sorted(set(bk) - set(ck)), sorted(set(ck) - set(bk))
        print(f"\n--- [{vid} vs BASE_S43_LIVE] DROP={len(dr)} (avg={np.mean([bk[k][1] for k in dr]) if dr else 0:+.2f}%) | ADD={len(ad)} (avg={np.mean([ck[k][1] for k in ad]) if ad else 0:+.2f}%) ---")
        for k in dr:
            diff_rows.append({"vid": vid, "act": "DROP", "dt": k[0], "sid": k[1], "c6": k[2], "name": bk[k][0], "ret": bk[k][1]})
            print(f"  DROP {k[0]} {k[1]:16s} {k[2]}{bk[k][0]} ({bk[k][1]:+.2f}%)")
        for k in ad:
            diff_rows.append({"vid": vid, "act": "ADD", "dt": k[0], "sid": k[1], "c6": k[2], "name": ck[k][0], "ret": ck[k][1]})
            print(f"  ADD  {k[0]} {k[1]:16s} {k[2]}{ck[k][0]} ({ck[k][1]:+.2f}%)")
    pd.DataFrame(diff_rows).to_csv(OUT_DIR / "layer3_s43_trade_diffs.csv", index=False)
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
