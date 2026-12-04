#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1b_is_combo_and_atomic_deep.py
==================================
Strictly on IS (2021-01-01..2024-12-31) ONLY!
Examines:
  1. Yearly IS (2021, 2022, 2023, 2024) breakdown of base vs LHB 1d vs normalized inst vs liquidity/runup vs Table 2 atomic factors.
  2. Why KCB underperformed in IS (liquidity / market cap / year / resonance).
  3. Cross-check of Table 2 atomic Dim A/B/C/D factors inside clean 1d liquid subset on IS.
  4. Multi-factor low-DOF combination tests strictly on IS.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import engine_eval as ev  # noqa: E402


def st_line(lbl: str, sub: pd.DataFrame, col: str = "d4_ret") -> None:
    s = sub[sub[col].notna()]
    if s.empty:
        print(f"  {lbl:50s} | n=  0")
        return
    r = s[col].to_numpy(dtype=np.float64)
    w, l = r[r > 0], r[r <= 0]
    plr = float(w.mean() / abs(l.mean())) if (len(w) and len(l) and l.mean() < 0) else (99.0 if len(w) else 0.0)
    coh = s.groupby("buy_date")[col].mean()
    cm = float(np.prod(1.0 + coh.to_numpy(dtype=np.float64)))
    print(f"  {lbl:50s} | n={len(r):3d} wr={((r>0).mean()*100):5.1f}% mean={r.mean()*100:+6.2f}% med={np.median(r)*100:+6.2f}% plr={plr:4.2f} coh={cm:6.3f}x")


def main() -> None:
    df = pd.read_parquet(CACHE_DIR / "master_full.parquet")
    fwd_paths = pickle.load(open(CACHE_DIR / "fwd_paths_full.pkl", "rb"))
    mkt_df = pd.read_parquet(CACHE_DIR / "market_daily_pit.parquet")
    cal = sorted(mkt_df["date"].unique().tolist())
    c300 = ev.load_csi300_daily(cal)

    df = ev.simulate_df(df, fwd_paths, {"base_h": 4}, fee_rt=0.003)
    df["d4_ret"] = df["net_ret"]
    df["yr"] = df["sig_date"].str[:4]

    is_df = df[df["sig_date"] <= "2024-12-31"].copy()

    print("=== 1. IS YEAR-BY-YEAR (2021..2024) BASE vs 1d vs CYB/KCB ===")
    for yr in ("2021", "2022", "2023", "2024"):
        ydf = is_df[is_df["yr"] == yr]
        st_line(f"{yr} Base (>=0.5yi)", ydf)
        st_line(f"{yr} Inst>=0.8yi (raw)", ydf[ydf["lhb_inst_net_yi"] >= 0.8])
        st_line(f"{yr} 1d>=0.5 & amt>=5yi", ydf[(ydf["lhb_1d_inst_net_yi"].fillna(0) >= 0.5) & (ydf["amt_yi"] >= 5.0)])
        st_line(f"{yr} CYB (>=0.5yi)", ydf[ydf["board_20cm"] == "CYB"])
        st_line(f"{yr} KCB (>=0.5yi)", ydf[ydf["board_20cm"] == "KCB"])

    print("\n=== 2. KCB IN IS: WHY DID IT FAIL IN 2021-2024? ===")
    kcb_is = is_df[is_df["board_20cm"] == "KCB"]
    st_line("KCB IS all", kcb_is)
    st_line("KCB IS amt_yi < 5", kcb_is[kcb_is["amt_yi"] < 5.0])
    st_line("KCB IS amt_yi >= 5", kcb_is[kcb_is["amt_yi"] >= 5.0])
    st_line("KCB IS ret_20d <= 0.50 & amt >= 5", kcb_is[(kcb_is["ret_20d"] <= 0.50) & (kcb_is["amt_yi"] >= 5.0)])
    st_line("KCB IS sub_ext_zt_amt_share <= 0.08 & amt >= 5", kcb_is[(kcb_is["sub_ext_zt_amt_share"] <= 0.08) & (kcb_is["amt_yi"] >= 5.0)])

    print("\n=== 3. IS TABLE 2 ATOMIC SCAN BY DIMENSION (ON CLEAN 1d >=0.5yi & amt>=5yi) ===")
    cln = is_df[(is_df["lhb_1d_inst_net_yi"].fillna(0) >= 0.5) & (is_df["amt_yi"] >= 5.0)].copy()
    st_line("Clean Base (IS 1d>=0.5 & amt>=5)", cln)
    st_line("Clean + ret_20d <= 0.50", cln[cln["ret_20d"] <= 0.50])
    st_line("Clean + mkt1T_norm >= 0.50", cln[cln["inst_1d_mkt1t_norm"] >= 0.50])

    dims = {
        "DimA_Money": [
            "sub_amt_share", "sub_amt_surge_20d", "sub_F_amt_share_1d_chg", "sub_F_amt_share_2d_chg",
            "sub_F_up_dn_spread_ratio", "sub_F_up_dn_spread_ratio_2d", "sub_F_rel_spread_ratio_2d", "sub_rk_spread_2d",
            "sub_F_big_core_up_2d", "sub_F_big_core_net", "sub_F_zt_1d", "sub_F_zt_breadth_2d",
            "sub_F_20cm_elastic_cnt_2d", "sub_F_early_seal_ratio_2d", "sub_F_consec_zt_2d",
            "sub_F_lhb_inst_cnt_2d", "sub_F_lhb_inst_net_2d_yi", "sub_F_beacon_20cm_08_cnt_2d",
            "sub_F_beacon_20cm_05_cnt_2d", "sub_score_track2_money", "sw2_score_track2_money",
        ],
        "DimB_Info": [
            "sub_F_flash_1d_z60", "sub_F_news_delta_5d", "sub_F_news_delta_7d", "sub_F_ir_cnt_5d",
            "sub_F_ir_z60", "sub_F_broker_z60", "sub_F_us_decouple_signal", "sub_F_reg_suppression_5d",
            "sub_score_track1_info", "sub_score_track3_static",
        ],
        "DimC_RotBleed": [
            "sub_F_rotation_velocity", "sub_rk_rot_vel", "sub_other_top1_r1", "sub_other_top1_zt_amt_share",
            "sub_other_top1_yizi_amt_share", "sub_ext_zt_amt_share", "sub_ext_yizi_amt_share",
            "sub_F_rel_strength_1d", "sub_F_rel_strength_2d", "sub_theme_r1", "sub_theme_rel_5d", "sub_theme_rel_10d",
            "sw2_ext_zt_amt_share", "sw2_F_rotation_velocity",
        ],
        "DimD_Reflex": [
            "sub_F_catalyst_waves_10d", "sub_F_news_to_flow_spiral", "sub_F_spiral_break_alert",
            "sub_F_diffusion_new_5d", "sub_F_diffusion_relay_5d", "sub_score_track4_reflex",
            "sw2_score_track4_reflex", "dual_t4", "dual_t4_nobrk",
        ],
    }
    y_c = cln["d4_ret"].to_numpy(dtype=np.float64)
    for dnm, cols in dims.items():
        print(f"  -- {dnm} (on Clean IS n={len(cln)}) --")
        rows = []
        for col in cols:
            if col not in cln.columns:
                continue
            x = pd.to_numeric(cln[col], errors="coerce").to_numpy(dtype=np.float64)
            v = np.isfinite(x) & np.isfinite(y_c)
            if v.sum() < 40 or np.std(x[v]) < 1e-12:
                continue
            rho, pv = stats.spearmanr(x[v], y_c[v])
            if len(np.unique(x[v])) <= 2:
                mh = x[v] == np.max(x[v])
                ml = x[v] == np.min(x[v])
            else:
                mh = x[v] >= np.nanpercentile(x[v], 50)
                ml = x[v] < np.nanpercentile(x[v], 50)
            hm = y_c[v][mh].mean() * 100.0
            lm = y_c[v][ml].mean() * 100.0
            rows.append((abs(rho), rho, pv, col, int(mh.sum()), (y_c[v][mh]>0).mean()*100, hm, int(ml.sum()), (y_c[v][ml]>0).mean()*100, lm))
        rows.sort(reverse=True)
        for _, rho, pv, col, nh, hwr, hm, nl, lwr, lm in rows[:6]:
            print(f"    {col:30s} | rho={rho:+.4f} p={pv:.3f} | hi({nh:3d}): {hwr:4.1f}% {hm:+6.2f}% vs lo({nl:3d}): {lwr:4.1f}% {lm:+6.2f}% | diff={hm-lm:+5.2f}pp")

    print("\n=== 4. STACKING LOW-DOF PILLAR 1-4 HYPOTHESES STRICTLY ON IS ===")
    # Test clean physical combinations on IS (NO P5 exit tree yet, NO P6 eco switch yet!)
    hyps = [
        ("H0: Raw Base (>=0.5yi)", pd.Series(True, index=is_df.index)),
        ("H0b: Raw Prototype (>=0.8yi max)", is_df["lhb_inst_net_yi"] >= 0.8),
        ("H1: +P1 (1d>=0.5yi, no 3d-only)", is_df["lhb_1d_inst_net_yi"].fillna(0) >= 0.5),
        ("H1b: +P1 (1d>=0.5 & mkt1T>=0.5)", (is_df["lhb_1d_inst_net_yi"].fillna(0) >= 0.5) & (is_df["inst_1d_mkt1t_norm"] >= 0.5)),
        ("H1c: +P1 (1d>=0.5 & mkt1T>=0.5 & n_neg==0)", (is_df["lhb_1d_inst_net_yi"].fillna(0) >= 0.5) & (is_df["inst_1d_mkt1t_norm"] >= 0.5) & (is_df["lhb_1d_n_inst_neg"] == 0)),
        ("H2: H1b + P2 (amt>=5 & ret20d<=0.50)", (is_df["lhb_1d_inst_net_yi"].fillna(0) >= 0.5) & (is_df["inst_1d_mkt1t_norm"] >= 0.5) & (is_df["amt_yi"] >= 5.0) & (is_df["ret_20d"] <= 0.50)),
        ("H2b: H1b + P2 (CYB or amt>=8, ret20d<=0.50)", (is_df["lhb_1d_inst_net_yi"].fillna(0) >= 0.5) & (is_df["inst_1d_mkt1t_norm"] >= 0.5) & ((is_df["board_20cm"] == "CYB") | (is_df["amt_yi"] >= 8.0)) & (is_df["amt_yi"] >= 5.0) & (is_df["ret_20d"] <= 0.50)),
        ("H3a: H2 + P3 (best_sub_brk==0 & sub_ext_zt<=0.10)", (is_df["lhb_1d_inst_net_yi"].fillna(0) >= 0.5) & (is_df["inst_1d_mkt1t_norm"] >= 0.5) & (is_df["amt_yi"] >= 5.0) & (is_df["ret_20d"] <= 0.50) & (is_df["sub_F_spiral_break_alert"].fillna(0)==0) & (is_df["sub_ext_zt_amt_share"].fillna(1)<=0.10)),
        ("H3b: H2 + P3 (best_sub_brk==0 & Q1 & rk_sp2d>=0.5)", (is_df["lhb_1d_inst_net_yi"].fillna(0) >= 0.5) & (is_df["inst_1d_mkt1t_norm"] >= 0.5) & (is_df["amt_yi"] >= 5.0) & (is_df["ret_20d"] <= 0.50) & (is_df["sub_F_spiral_break_alert"].fillna(0)==0) & (is_df["sub_quadrant"]=="Q1_Resonance") & (is_df["sub_rk_spread_2d"]>=0.50)),
        ("H3c: H2 + P3 (sub_ext_zt<=0.08 & sub_rk_spread_2d>=0.45 & best_sub_brk==0)", (is_df["lhb_1d_inst_net_yi"].fillna(0) >= 0.5) & (is_df["inst_1d_mkt1t_norm"] >= 0.5) & (is_df["amt_yi"] >= 5.0) & (is_df["ret_20d"] <= 0.50) & (is_df["sub_F_spiral_break_alert"].fillna(0)==0) & (is_df["sub_ext_zt_amt_share"].fillna(1)<=0.08) & (is_df["sub_rk_spread_2d"]>=0.45)),
        ("H3d: H2 + P3 (dual_t4>=45 & best_sub_brk==0 & sub_ext_zt<=0.08)", (is_df["lhb_1d_inst_net_yi"].fillna(0) >= 0.5) & (is_df["inst_1d_mkt1t_norm"] >= 0.5) & (is_df["amt_yi"] >= 5.0) & (is_df["ret_20d"] <= 0.50) & (is_df["dual_t4"]>=45.0) & (is_df["sub_F_spiral_break_alert"].fillna(0)==0) & (is_df["sub_ext_zt_amt_share"].fillna(1)<=0.08)),
        ("H4: H3c + P4 (open_ret <= +8% & >= -3%)", (is_df["lhb_1d_inst_net_yi"].fillna(0) >= 0.5) & (is_df["inst_1d_mkt1t_norm"] >= 0.5) & (is_df["amt_yi"] >= 5.0) & (is_df["ret_20d"] <= 0.50) & (is_df["sub_F_spiral_break_alert"].fillna(0)==0) & (is_df["sub_ext_zt_amt_share"].fillna(1)<=0.08) & (is_df["sub_rk_spread_2d"]>=0.45) & (is_df["t1_open_ret"]>=-0.03) & (is_df["t1_open_ret"]<=0.08)),
    ]
    for nm, m in hyps:
        sub_h = is_df[m].copy()
        st_line(nm, sub_h)
        if len(sub_h) >= 15:
            sub_h["_rk"] = sub_h["sub_rk_spread_2d"].fillna(0.5) * 10 + sub_h["inst_1d_mkt1t_norm"].fillna(0)
            r_s1 = ev.eval_s1_and_ew(sub_h, cal, c300, "2021-01-01", "2024-12-31", rank_col="_rk")
            s1 = r_s1["s1"]
            print(f"      -> S1: n={s1['n']:3d} wr={s1['wr']:4.1f}% mean={s1['mean']:+6.2f}% mult={s1['mult']:6.3f}x mdd={s1['mdd']:4.1f}% (vs CSI300 {s1['excess_csi300_pp']:+6.1f}pp)")


if __name__ == "__main__":
    main()
