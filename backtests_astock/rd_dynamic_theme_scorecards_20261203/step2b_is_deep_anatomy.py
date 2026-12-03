#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2b_is_deep_anatomy.py
Deep In-Sample (<= 2024-12-31 ONLY) monotonic buckets, 2021-22 vs 2023-24 consistency,
orthogonality vs existing base scores, and perturbation plateaus across M1..M4.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
REP_DIR = OUT_DIR / "reports"


def bucket_table(df: pd.DataFrame, ret_col: str, col: str, bins: list, labels: list[str], yr_col: str = "buy_date") -> str:
    s = pd.to_numeric(df[col], errors="coerce")
    cat = pd.cut(s, bins=bins, labels=labels, include_lowest=True)
    lines = []
    for lb in labels:
        m = (cat == lb).to_numpy()
        r = df.loc[m, ret_col].to_numpy(float)
        r = r[np.isfinite(r)]
        if len(r) == 0:
            lines.append(f"  {str(lb):18s}: n=  0")
            continue
        m_e = m & (df[yr_col].astype(str) <= "2022-12-31").to_numpy()
        m_l = m & (df[yr_col].astype(str) >= "2023-01-01").to_numpy()
        re = df.loc[m_e, ret_col].to_numpy(float); re = re[np.isfinite(re)]
        rl = df.loc[m_l, ret_col].to_numpy(float); rl = rl[np.isfinite(rl)]
        se = f"{re.mean()*100:+5.2f}%(n={len(re)})" if len(re) else "NA"
        sl = f"{rl.mean()*100:+5.2f}%(n={len(rl)})" if len(rl) else "NA"
        lines.append(
            f"  {str(lb):18s}: n={len(r):3d} | WR={((r>0).mean()*100):4.1f}% | mean={r.mean()*100:+6.2f}% | med={np.median(r)*100:+6.2f}% | 21-22:{se:13s} 23-24:{sl}"
        )
    return "\n".join(lines)


def check_20cm(d20: pd.DataFrame) -> None:
    print("\n================ 1. 20cm IN-SAMPLE ANATOMY (<=2024-12-31) ================")
    for lbl, sub in [("20cm_ALL(n=569)", d20), ("20cm_A76(n=357)", d20[d20["score"] >= 76]), ("20cm_S80(n=236)", d20[d20["score"] >= 80])]:
        print(f"\n--- {lbl} base_wr={(sub.net_ret>0).mean()*100:.1f}%, base_mean={sub.net_ret.mean()*100:+.2f}% ---")
        print("[M1] m1_early_turn_1d:")
        print(bucket_table(sub, "net_ret", "m1_early_turn_1d", [-0.1, 0.5, 1.5, 3.5, 999], ["0", "1", "2-3", ">=4"]))
        print("[M1] m1_zt_1d:")
        print(bucket_table(sub, "net_ret", "m1_zt_1d", [-0.1, 0.5, 1.5, 3.5, 7.5, 999], ["0", "1", "2-3", "4-7", ">=8"]))
        print("[M1] m1_pion_sh_1d:")
        print(bucket_table(sub, "net_ret", "m1_pion_sh_1d", [-0.1, 0.001, 0.06, 0.12, 0.22, 1.1], ["0", "(0,0.06]", "(0.06,0.12]", "(0.12,0.22]", ">0.22"]))
        print("[M1_X] m1_x_lb2_1d:")
        print(bucket_table(sub, "net_ret", "m1_x_lb2_1d", [-0.1, 0.5, 1.5, 999], ["0", "1", ">=2"]))
        print("[M1_X] m1_x_20cm_1d:")
        print(bucket_table(sub, "net_ret", "m1_x_20cm_1d", [-0.1, 0.5, 1.5, 999], ["0(self?)", "1", ">=2"]))
        print("[M2] dead narrative (heat_z60 >= 0.8 & sw2_ew_ret5 <= 0.01) vs rest:")
        fa = (sub["m2_sw2_flash_avail"] == 1)
        m_dead = fa & (sub["m2_sw2_heat_z60"] >= 0.8) & (sub["m2_sw2_ew_ret5"] <= 0.01)
        m_dead_rk = fa & (sub["m2_sw2_flash_rk5"] >= 0.70) & (sub["m2_sw2_ew_ret5"] <= 0.005) & (sub["m2_sw2_zt5"] <= 2)
        for dnm, mk in [("dead_hz0.8_px01", m_dead), ("dead_rk0.7_px005_zt2", m_dead_rk)]:
            r1 = sub.loc[mk, "net_ret"].to_numpy(float); r0 = sub.loc[~mk, "net_ret"].to_numpy(float)
            e1 = sub.loc[mk & (sub["buy_date"] <= "2022-12-31"), "net_ret"].mean()*100 if (mk & (sub["buy_date"] <= "2022-12-31")).any() else np.nan
            l1 = sub.loc[mk & (sub["buy_date"] >= "2023-01-01"), "net_ret"].mean()*100 if (mk & (sub["buy_date"] >= "2023-01-01")).any() else np.nan
            print(f"  {dnm:22s}: hit n={len(r1):3d} WR={(r1>0).mean()*100:4.1f}% mean={r1.mean()*100:+5.2f}% (21-22:{e1:+5.2f}% 23-24:{l1:+5.2f}%) vs not n={len(r0):3d} mean={r0.mean()*100:+5.2f}%")
        print("[M3] m3_best_ml_gap:")
        print(bucket_table(sub, "net_ret", "m3_best_ml_gap", [-0.1, 7.5, 35.5, 90.5, 1000], ["1-7(hot)", "8-35(recent)", "36-90(mid)", ">90(old)"]))
        print("[M4] m4_t1_peer_yizi_cnt:")
        print(bucket_table(sub, "net_ret", "m4_t1_peer_yizi_cnt", [-0.1, 0.5, 1.5, 999], ["0", "1", ">=2"]))
        print("[M4] m4_t1_peer_open_avg:")
        print(bucket_table(sub, "net_ret", "m4_t1_peer_open_avg", [-1.0, -0.02, 0.01, 0.035, 0.06, 1.0], ["<-2%", "[-2,1%]", "(1,3.5%]", "(3.5,6%]", ">6%"]))
        print("[M4] m4_t0_yizi_cnt:")
        print(bucket_table(sub, "net_ret", "m4_t0_yizi_cnt", [-0.1, 0.5, 1.5, 999], ["0", "1", ">=2"]))


def check_fangong(fg: pd.DataFrame) -> None:
    print("\n================ 2. FANGONG IN-SAMPLE ANATOMY (<=2024-12-31) ================")
    fg17 = fg[fg["in_tape17"]].copy().reset_index(drop=True)
    fg17["ret_h5_exwave"] = fg17["ret_h5"] - fg17.groupby("t0_date")["ret_h5"].transform("mean")
    fg17["m4_rk"] = fg17.groupby("t0_date")["M4_PureTape_Integer"].rank(ascending=False, method="first")
    # Residual beyond M4_PureTape_Integer: regress/demean within M4 rank bands or check within Top15
    top15 = fg17[fg17["m4_rk"] <= 15].copy().reset_index(drop=True)
    top15["ret_h5_ex15"] = top15["ret_h5"] - top15.groupby("t0_date")["ret_h5"].transform("mean")

    for lbl, sub, rc in [("fg17_ALL(n=1209, exwave)", fg17, "ret_h5_exwave"), ("fg17_Top15(n=185, ex15)", top15, "ret_h5_ex15")]:
        print(f"\n--- {lbl} ---")
        print("[M1] m1_zt_1d:")
        print(bucket_table(sub, rc, "m1_zt_1d", [-0.1, 0.5, 2.5, 5.5, 999], ["0", "1-2", "3-5", ">=6"]))
        print("[M1] m1_early_turn_3d:")
        print(bucket_table(sub, rc, "m1_early_turn_3d", [-0.1, 0.5, 2.5, 5.5, 999], ["0", "1-2", "3-5", ">=6"]))
        print("[M1] m1_pion_sh_3d:")
        print(bucket_table(sub, rc, "m1_pion_sh_3d", [-0.1, 0.001, 0.04, 0.08, 0.16, 1.1], ["0", "(0,0.04]", "(0.04,0.08]", "(0.08,0.16]", ">0.16"]))
        print("[M1] m1_big_yizi_1d:")
        print(bucket_table(sub, rc, "m1_big_yizi_1d", [-0.1, 0.5, 999], ["0", ">=1"]))
        print("[M2] m2_sw2_news_minus_px:")
        print(bucket_table(sub, rc, "m2_sw2_news_minus_px", [-1.5, -0.3, 0.0, 0.3, 1.5], ["<-0.3(quiet+up)", "[-0.3,0]", "(0,0.3]", ">0.3(hot+down)"]))
        print("[M3] m3_best_ml_gap:")
        print(bucket_table(sub, rc, "m3_best_ml_gap", [-0.1, 7.5, 35.5, 90.5, 1000], ["1-7(hot)", "8-35(recent)", "36-90(mid)", ">90(old)"]))
        print("[M3] m3_awake_strict / loose:")
        for c in ("m3_awake_strict", "m3_awake_loose", "m3_climax_cont"):
            m = sub[c] == 1
            print(f"  {c:18s}: hit n={m.sum():3d} mean={sub.loc[m, rc].mean()*100:+5.2f}% vs not n={(~m).sum():3d} mean={sub.loc[~m, rc].mean()*100:+5.2f}%")
        print("[M4] m4_t0_yizi_cnt:")
        print(bucket_table(sub, rc, "m4_t0_yizi_cnt", [-0.1, 0.5, 1.5, 999], ["0", "1", ">=2"]))
        print("[M4] m4_t1_peer_open_avg:")
        print(bucket_table(sub, rc, "m4_t1_peer_open_avg", [-1.0, -0.01, 0.02, 0.045, 1.0], ["<-1%", "[-1,2%]", "(2,4.5%]", ">4.5%"]))
        print("[M4] m4_t1_peer_yizi_cnt:")
        print(bucket_table(sub, rc, "m4_t1_peer_yizi_cnt", [-0.1, 0.5, 1.5, 999], ["0", "1", ">=2"]))


def check_high(dh: pd.DataFrame, dhw: pd.DataFrame) -> None:
    print("\n================ 3. HIGH_DRAGON IN-SAMPLE ANATOMY (<=2024-12-31) ================")
    dhw4 = dhw[dhw["prev_streak"] >= 4].copy().reset_index(drop=True)
    for lbl, sub, rc in [("high_sy_wide3(n=256)", dhw, "net_ret"), ("high_sy_wide4(n=115)", dhw4, "net_ret"), ("high_official(n=24)", dh, "net_ret_030")]:
        print(f"\n--- {lbl} base_wr={(sub[rc]>0).mean()*100:.1f}%, base_mean={sub[rc].mean()*100:+.2f}% ---")
        print("[M1] m1_early_turn_3d:")
        print(bucket_table(sub, rc, "m1_early_turn_3d", [-0.1, 1.5, 3.5, 6.5, 999], ["0-1", "2-3", "4-6", ">=7"]))
        print("[M1] m1_pion_sh_3d:")
        print(bucket_table(sub, rc, "m1_pion_sh_3d", [-0.1, 0.04, 0.12, 0.22, 1.1], ["<=0.04", "(0.04,0.12]", "(0.12,0.22]", ">0.22"]))
        print("[M1] m1_zt_1d:")
        print(bucket_table(sub, rc, "m1_zt_1d", [-0.1, 1.5, 4.5, 8.5, 999], ["0-1", "2-4", "5-8", ">=9"]))
        print("[M2] m2_sw2_news_minus_px:")
        print(bucket_table(sub, rc, "m2_sw2_news_minus_px", [-1.5, -0.2, 0.2, 1.5], ["<-0.2", "[-0.2,0.2]", ">0.2(dead)"]))
        print("[M3] m3_best_ml_gap:")
        print(bucket_table(sub, rc, "m3_best_ml_gap", [-0.1, 7.5, 35.5, 90.5, 1000], ["1-7(hot)", "8-35(recent)", "36-90(mid)", ">90(old)"]))
        print("[M4] m4_t1_peer_open_avg:")
        print(bucket_table(sub, rc, "m4_t1_peer_open_avg", [-1.0, -0.01, 0.025, 0.05, 1.0], ["<-1%", "[-1,2.5%]", "(2.5,5%]", ">5%"]))
        print("[M4] m4_t1_peer_yizi_cnt:")
        print(bucket_table(sub, rc, "m4_t1_peer_yizi_cnt", [-0.1, 0.5, 1.5, 999], ["0", "1", ">=2"]))


def check_controls(pools: dict) -> None:
    print("\n================ 4. CONTROLS IN-SAMPLE ANATOMY (<=2024-12-31) ================")
    for sk in ("1to2", "2to3", "3to4", "4to5"):
        sub = pools[sk]
        print(f"\n--- ctrl_{sk} (n={len(sub)}, pass={(sub['is_pass_official']==1).sum() if 'is_pass_official' in sub else 'NA'}) ---")
        print("[M1] m1_pion_sh_1d:")
        print(bucket_table(sub, "net_ret_030", "m1_pion_sh_1d", [-0.1, 0.04, 0.12, 0.22, 1.1], ["<=0.04", "(0.04,0.12]", "(0.12,0.22]", ">0.22"]))
        print("[M2] dead_rk0.7_px01:")
        mk = (sub["m2_sw2_flash_avail"] == 1) & (sub["m2_sw2_flash_rk5"] >= 0.70) & (sub["m2_sw2_ew_ret5"] <= 0.01)
        print(f"  dead_rk0.7_px01: hit n={mk.sum():3d} mean={sub.loc[mk,'net_ret_030'].mean()*100:+5.2f}% vs not n={(~mk).sum():3d} mean={sub.loc[~mk,'net_ret_030'].mean()*100:+5.2f}%")
        print("[M4] m4_t0_yizi_cnt & m4_t1_peer_neg2_ratio:")
        print(bucket_table(sub, "net_ret_030", "m4_t0_yizi_cnt", [-0.1, 0.5, 1.5, 999], ["0", "1", ">=2"]))
        print(bucket_table(sub, "net_ret_030", "m4_t1_peer_open_avg", [-1.0, -0.02, 0.01, 0.04, 1.0], ["<-2%", "[-2,1%]", "(1,4%]", ">4%"]))


def main() -> None:
    tr = pickle.load(open(CACHE_DIR / "pit_enriched_trunc2024.pkl", "rb"))
    pools = tr["pools"]
    check_20cm(pools["20cm"])
    check_fangong(pools["fangong"])
    check_high(pools["high"], pools["high_sy_wide"])
    check_controls(pools)


if __name__ == "__main__":
    main()
