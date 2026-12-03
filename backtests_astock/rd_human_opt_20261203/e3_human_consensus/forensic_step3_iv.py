#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Forensic Analysis on V3_DEINF600 & V3_ELITE600 Trades + Dual-Engine Hard-Catalyst Scan
(STRICTLY IS + VAL ONLY — ZERO VAULT PEEKING!)
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SRC_E3 = ROOT / "sim-portfolio/backtests_astock/rd_500vec_20261203/e3_20cm_500vec"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"

sys.path.insert(0, str(SRC_E3))
sys.path.insert(0, str(OUT_DIR))
import e3v3_loader  # noqa: E402
e3v3_loader.CACHE_DIR = CACHE_DIR

from e3v3_eval import EX924_HI, EX924_LO, select_s1_trades  # noqa: E402
from e3v3_exits import EXIT_CONFIGS, simulate_exit_vec  # noqa: E402
from e3v3_scorecards import attach_eco_flags, compute_sc_v3_deinf600, compute_sc_v3_elite600  # noqa: E402
from e3h_name_consensus import build_name_consensus_ctx, enrich_name_consensus, get_pit_stock_name  # noqa: E402

EXIT_CONFIGS["X2_TP25_EXT8_NBL"] = dict(
    base_h=5, ext_h=8, ext_min_cum=0.0, zt_cap_h=13, tp_intra=0.25, sl_close=-0.08, sl_intra=None,
    brk_low=False, t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None, trail=None, sell_zb=False, extend_zt=True,
)
EXIT_CONFIGS["X3_TP30_EXT8_NBL"] = dict(
    base_h=5, ext_h=8, ext_min_cum=0.0, zt_cap_h=13, tp_intra=0.30, sl_close=-0.08, sl_intra=None,
    brk_low=False, t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None, trail=None, sell_zb=False, extend_zt=True,
)
EXIT_CONFIGS["X4_TP30_TR65_EXT8"] = dict(
    base_h=5, ext_h=8, ext_min_cum=0.02, zt_cap_h=13, tp_intra=0.30, sl_close=-0.08, sl_intra=None,
    brk_low=False, t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None, trail="close_65", sell_zb=False, extend_zt=True,
)


def base_entry_mask(df: pd.DataFrame, min_amt: float = 3000.0) -> pd.Series:
    return (
        (df["cand_amt_wan"] >= min_amt)
        & (df["float_mv_yi"] <= 90.0)
        & (df["ret1_sig"].between(0.03, 0.18))
        & (df["r5_prev"] <= 0.20)
        & ((df["vol_ma20_ratio"] >= 1.2) | (df["vol_prev_ratio"] >= 1.2))
        & (df["eco_r10_pass"])
    )


def main() -> None:
    d = e3v3_loader.load_e3v3_data(start_slice="2019-05-01", end_cutoff="2026-12-01", use_cache=True)
    nc_ctx = build_name_consensus_ctx(d, end_cutoff="2026-12-01")
    df_w = pd.read_parquet(SRC_E3 / "_cache/wide_20cm_600vec.parquet")
    df_iv = df_w[df_w["buy_date"] <= "2025-06-30"].copy()
    del df_w
    df_iv = attach_eco_flags(df_iv, d)
    trad = compute_sc_v3_elite600(compute_sc_v3_deinf600(df_iv[base_entry_mask(df_iv, 3000.0)].copy()))
    trad = trad[~((trad["buy_date"] >= EX924_LO) & (trad["buy_date"] <= EX924_HI))].copy()
    trad, _ = enrich_name_consensus(trad, d, nc_ctx)
    trad["pit_name"] = [get_pit_stock_name(nc_ctx, int(r.sig_ti), int(r.j))[0] for r in trad.itertuples(index=False)]

    ce = trad[(trad["elite_sc_int"] >= 80) & (trad["d12_zb20_rate"] > 0.001)].copy()
    for rl in ("E11_TP15_EXT8_NBL", "X3_TP30_EXT8_NBL", "X4_TP30_TR65_EXT8"):
        g, ex, rsn = simulate_exit_vec(ce, d, rl, "EOD")
        ce[f"g_{rl}"] = g
        ce[f"ex_{rl}"] = ex
        ce[f"rsn_{rl}"] = rsn

    tr_e = select_s1_trades(ce[ce["elite_sc_int"] >= 82], "g_X3_TP30_EXT8_NBL", "ex_X3_TP30_EXT8_NBL", rk_col="elite_score", bps=50, lo="2020-08-24", hi="2025-06-30", ex924=True)
    tr_e["split"] = np.where(tr_e["buy_date"] <= "2023-12-31", "IS", "VAL")
    print(f"=== 1. V3_ELITE>=82 + X3_TP30 All {len(tr_e)} IS+VAL S1 Trades ===")
    cols = ["buy_date", "split", "code", "pit_name", "theme", "elite_sc_int", "sc_int", "d4_fmv_yi", "d4_close_raw", "d10_real_turn_pct", "d1_th_20cm_share", "d12_rd049_y_eco", "d11_sw2_dd120", "d3_pos60", "d3_zt_cnt_60d", "n1_is_chinext_301", "n1_star_x_tech_theme", "n4_hc_preann_high_growth", "net", "rsn_X3_TP30_EXT8_NBL"]
    print(tr_e[cols].to_string(index=False))

    # Compare eco_v3_pass, r10, etc. inside V3_ELITE >= 82 & >= 80
    print("\n=== 2. What Filters / Rules Improve V3_ELITE (IS & VAL) Toward >=65% WR & ~+8-10% Mean? ===")
    for thr in (82, 83, 84, 85, 86):
        for fn_lbl, m_fn in [
            ("zb20>0", lambda df: df["d12_zb20_rate"] > 0.001),
            ("zb20>0 & eco_v3", lambda df: (df["d12_zb20_rate"] > 0.001) & df["eco_v3_pass"]),
            ("zb20>0 & ~rturn25 & ~surf & ~reg30", lambda df: (df["d12_zb20_rate"] > 0.001) & (df["d10_real_turn_pct"] < 25.0) & (df["n4_lhb_oneday_surf_trap"] < 0.5) & (df["n4_reg_notice_30d_cnt"] == 0)),
            ("zb20>0 & eco_v3 & ~rturn25 & ~surf", lambda df: (df["d12_zb20_rate"] > 0.001) & df["eco_v3_pass"] & (df["d10_real_turn_pct"] < 25.0) & (df["n4_lhb_oneday_surf_trap"] < 0.5)),
            ("zb20>0 & price<50 & ~301 & ~rturn25", lambda df: (df["d12_zb20_rate"] > 0.001) & (df["d4_close_raw"] < 50.0) & (df["n1_is_chinext_301"] < 0.5) & (df["d10_real_turn_pct"] < 25.0)),
        ]:
            sub = ce[(ce["elite_sc_int"] >= thr) & m_fn(ce)]
            for rl in ("X3_TP30_EXT8_NBL", "X4_TP30_TR65_EXT8"):
                ti_s = select_s1_trades(sub, f"g_{rl}", f"ex_{rl}", rk_col="elite_score", bps=50, lo="2020-08-24", hi="2023-12-31", ex924=False)
                tv_s = select_s1_trades(sub, f"g_{rl}", f"ex_{rl}", rk_col="elite_score", bps=50, lo="2024-01-01", hi="2025-06-30", ex924=True)
                tb_s = pd.concat([ti_s, tv_s], ignore_index=True)
                if len(ti_s) >= 8 and len(tv_s) >= 5:
                    mi = float(np.prod(1.0 + ti_s["net"]))
                    mv = float(np.prod(1.0 + tv_s["net"]))
                    print(f"  thr>={thr} | {fn_lbl:36s} | {rl:17s} | IS:n={len(ti_s):2d} {mi:5.2f}x wr={(ti_s['net']>0).mean()*100:4.1f}% m={ti_s['net'].mean()*100:+5.2f}% | VAL:n={len(tv_s):2d} {mv:5.2f}x wr={(tv_s['net']>0).mean()*100:4.1f}% m={tv_s['net'].mean()*100:+5.2f}% | IV:wr={(tb_s['net']>0).mean()*100:4.1f}% m={tb_s['net'].mean()*100:+5.2f}%")

    # 3. Scan Hard-Catalyst + Hot Theme combos in tradable IS+VAL
    print("\n=== 3. Hard-Catalyst Resonance Combos inside Tradable IS+VAL ===")
    cd_iv = trad.copy()
    g_x3, ex_x3, _ = simulate_exit_vec(cd_iv[cd_iv["sc_int"] >= 70], d, "X3_TP30_EXT8_NBL", "EOD")
    sub70 = cd_iv[cd_iv["sc_int"] >= 70].copy()
    sub70["g_x3"], sub70["ex_x3"] = g_x3, ex_x3
    for lbl, m in [
        ("sc>=74 & eco_v3 & preann_amp50", (sub70["sc_int"] >= 74) & sub70["eco_v3_pass"] & (sub70["n4_hc_preann_high_growth"] > 0.5)),
        ("sc>=72 & eco_v3 & hc_earn_x_hot", (sub70["sc_int"] >= 72) & sub70["eco_v3_pass"] & (sub70["n4_hc_earn_x_hot"] > 0.5)),
        ("sc>=74 & eco_v3 & fn_pos_cat_3d", (sub70["sc_int"] >= 74) & sub70["eco_v3_pass"] & (sub70["d13_fn_pos_cat_3d"] >= 1.0)),
        ("sc>=74 & eco_v3 & (preann_amp50 | fn_pos_3d)", (sub70["sc_int"] >= 74) & sub70["eco_v3_pass"] & ((sub70["n4_hc_preann_high_growth"] > 0.5) | (sub70["d13_fn_pos_cat_3d"] >= 1.0))),
        ("sc>=76 & eco_v3 & ~301 & ~rturn25 & price<50", (sub70["sc_int"] >= 76) & sub70["eco_v3_pass"] & (sub70["n1_is_chinext_301"] < 0.5) & (sub70["d10_real_turn_pct"] < 25.0) & (sub70["d4_close_raw"] < 50.0)),
    ]:
        s_m = sub70[m]
        ti_s = select_s1_trades(s_m, "g_x3", "ex_x3", rk_col="score", bps=50, lo="2020-08-24", hi="2023-12-31", ex924=False)
        tv_s = select_s1_trades(s_m, "g_x3", "ex_x3", rk_col="score", bps=50, lo="2024-01-01", hi="2025-06-30", ex924=True)
        print(f"  {lbl:46s} | cand={len(s_m):4d} | IS:n={len(ti_s):2d} wr={(ti_s['net']>0).mean()*100 if len(ti_s) else 0:4.1f}% m={ti_s['net'].mean()*100 if len(ti_s) else 0:+5.2f}% mult={np.prod(1+ti_s['net']) if len(ti_s) else 1:5.2f}x | VAL:n={len(tv_s):2d} wr={(tv_s['net']>0).mean()*100 if len(tv_s) else 0:4.1f}% m={tv_s['net'].mean()*100 if len(tv_s) else 0:+5.2f}% mult={np.prod(1+tv_s['net']) if len(tv_s) else 1:5.2f}x")


if __name__ == "__main__":
    main()
