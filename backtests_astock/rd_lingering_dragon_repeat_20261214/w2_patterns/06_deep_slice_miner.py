#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""06_deep_slice_miner.py — Exhaustive fast grid search across Families A..F for 5Y & 2025-2026 transient gems."""
from __future__ import annotations

import os, sys, time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w2_patterns"
CACHE_DIR = OUT_DIR / "_cache"

sys.path.insert(0, str(SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/transient_26h2"))
sys.path.insert(0, str(OUT_DIR))
import _common_26h2 as c26  # noqa: E402
import eval_lib as ev  # noqa: E402


def fast_probe_grid(u: pd.DataFrame) -> pd.DataFrame:
    """Fast vectorized DEW + trade count screen across hundreds of orthogonal hypotheses."""
    base = (~u["is_shigh_d1"]) & u["buyable_open"]
    a14 = u["a14_pass"]
    d = u["date"].to_numpy()
    m_p1 = (d >= "2021-11-01") & (d <= "2024-10-31")
    m_p2 = (d >= "2025-01-01") & (d <= "2025-12-31")
    m_p3 = (d >= "2026-01-01") & (d <= "2026-12-11")
    m_p4 = (d >= "2026-07-01") & (d <= "2026-12-11")

    exits = {
        "t1o": u["g_t1o"].to_numpy(float) - 0.008,
        "t1c": u["g_t1c"].to_numpy(float) - 0.008,
        "t3c": u["g_t3c"].to_numpy(float) - 0.008,
        "zt93": u["g_zt93"].to_numpy(float) - 0.008,
        "ma5": u["g_ma5"].to_numpy(float) - 0.008,
        "trail": u["g_trail"].to_numpy(float) - 0.008,
    }

    # Pre-encode dates as integers for ultra-fast groupby mean
    _, d_int = np.unique(d, return_inverse=True)

    def eval_mask(fam: str, name: str, m_np: np.ndarray):
        out = []
        for em, r_arr in exits.items():
            ok = m_np & np.isfinite(r_arr)
            n3 = int((ok & m_p3).sum())
            n2 = int((ok & m_p2).sum())
            n4 = int((ok & m_p4).sum())
            if n3 < 10 and n2 < 10:
                continue
            def _dew(mw):
                idx = np.flatnonzero(ok & mw)
                if len(idx) == 0:
                    return 0, np.nan, 0.0
                di = d_int[idx]
                rv = r_arr[idx]
                _, inv = np.unique(di, return_inverse=True)
                sums = np.bincount(inv, weights=rv)
                cnts = np.bincount(inv)
                return len(idx), float((sums / cnts).mean() * 100.0), float((rv > 0).mean() * 100.0)
            n1, d1, w1 = _dew(m_p1)
            n2, d2, w2 = _dew(m_p2)
            n3, d3, w3 = _dew(m_p3)
            n4, d4, w4 = _dew(m_p4)
            # Keep if 5Y promising OR 2025-2026 transient promising OR 2026 promising
            perm = (n1 >= 25 and n2 >= 10 and n3 >= 10 and d1 > 0.1 and d2 > 0.1 and d3 > 0.1)
            trans_2526 = (n2 >= 10 and n3 >= 10 and d2 > 0.3 and d3 > 0.3 and d4 > 0.0)
            trans_26 = (n3 >= 15 and n4 >= 8 and d3 > 0.5 and d4 > 0.5)
            if perm or trans_2526 or trans_26:
                out.append({
                    "family": fam, "name": name, "exit": em,
                    "perm": perm, "trans2526": trans_2526, "trans26": trans_26,
                    "n1": n1, "d1%": round(d1, 2), "w1%": round(w1, 1),
                    "n2": n2, "d2%": round(d2, 2), "w2%": round(w2, 1),
                    "n3": n3, "d3%": round(d3, 2), "w3%": round(w3, 1),
                    "n4": n4, "d4%": round(d4, 2), "w4%": round(w4, 1),
                })
        return out

    rows = []
    sp1 = (base & a14 & u["is_species1"]).to_numpy()
    sp2 = (base & a14 & u["is_species2"]).to_numpy()
    is20 = (u["mkt"] == "20cm").to_numpy()
    is10 = ~is20
    ds = u["t1_ds_zt"].fillna(999).to_numpy()
    t1r = u["t1_ret"].fillna(0).to_numpy()
    opr = u["open_ret"].fillna(0).to_numpy()
    avr = u["t1_amt_vs_ma5"].fillna(99).to_numpy()
    dm5 = u["t1_dist_ma5"].fillna(-9).to_numpy()
    dm10 = u["t1_dist_ma10"].fillna(-9).to_numpy()
    dm20 = u["t1_dist_ma20"].fillna(-9).to_numpy()
    dd25 = u["t1_dd_from_peak25"].fillna(-9).to_numpy()
    lasa = u["t1_lhb_lasa_buy_pct"].fillna(0).to_numpy()
    miss = u["we_miss_streak"].fillna(99).to_numpy()
    mkt_t = u["t1_mkt_t"].fillna(0).to_numpy()
    adv = u["t1_adv_pct"].fillna(50).to_numpy()
    amt = u["t1_amt_yi"].fillna(0).to_numpy()
    zt20 = u["t1_zt_cnt_20d"].fillna(0).to_numpy()
    cyin = u["t1_consec_yin"].fillna(0).to_numpy()
    sh_lo = u["t1_lower_shadow"].fillna(0).to_numpy()
    rt = u["t1_real_turn"].fillna(0).to_numpy()
    abn = u["t1_min_abn_space"].fillna(999).to_numpy()
    a13_only = (~u["t1_zdjk_active"].fillna(False) & (u["t1_reg_letter_10d"].fillna(0) == 0) & (u["t1_halt_10d"].fillna(0) == 0) & ~u["t1_tox_90d"].fillna(False) & (u["t1_space_10d"] > 0)).to_numpy()

    # Grid A: Sharp dip / anti-nuclear (10cm & 20cm)
    for m_b, bname in [(is10, "10cm"), (is20, "20cm")]:
        for ds_hi in (2, 3, 5, 8):
            for drop in (-0.03, -0.05, -0.07, -0.09):
                for op_lo, op_hi in [(-0.08, -0.02), (-0.05, -0.01), (-0.03, 0.01), (0.01, 0.05), (-0.06, 0.02)]:
                    for f_nm, f_m in [("all", np.ones(len(u), bool)), ("noLasa", lasa < 15), ("shrink08", avr <= 0.8), ("miss0", miss == 0), ("adv<35", adv < 35), ("mkt>=1.3T", mkt_t >= 1.3)]:
                        m = sp1 & m_b & (ds >= 1) & (ds <= ds_hi) & (t1r <= drop) & (opr >= op_lo) & (opr <= op_hi) & f_m
                        rows.extend(eval_mask("Family_A", f"A_{bname}_ds1_{ds_hi}_drop{int(drop*100)}_op{int(op_lo*100)}_{int(op_hi*100)}_{f_nm}", m))

    # Grid B: Horizontal platform lingering (ds 3..20, no A-kill)
    for m_b, bname in [(is10, "10cm"), (is20, "20cm"), (np.ones(len(u), bool), "all")]:
        for dd_min in (-0.15, -0.20, -0.25):
            for op_lo, op_hi in [(-0.03, 0.01), (0.01, 0.045), (0.02, 0.06)]:
                for f_nm, f_m in [("miss0_noLasa", (miss == 0) & (lasa < 15)), ("shrink075", avr <= 0.75), ("volExp13", (avr >= 1.3) & (t1r > 0)), ("mkt>=1.3T_miss0", (mkt_t >= 1.3) & (miss == 0)), ("sw2_surge", (u["t1_sw2_amt_surge20"].fillna(0) >= 1.3).to_numpy())]:
                    m = sp1 & m_b & (ds >= 3) & (ds <= 20) & (dd25 >= dd_min) & (dm20 >= -0.02) & (opr >= op_lo) & (opr <= op_hi) & f_m
                    rows.extend(eval_mask("Family_B", f"B_{bname}_dd{int(dd_min*100)}_op{int(op_lo*100)}_{int(op_hi*100)}_{f_nm}", m))

    # Grid C: Rebound / multi-yin / abn-controlled
    for abn_hi in (10.0, 12.0, 15.0, 18.0):
        for op_lo, op_hi in [(-0.05, 0.05), (-0.03, 0.03), (-0.04, 0.01)]:
            for f_nm, f_m in [("all", np.ones(len(u), bool)), ("noLasa", lasa < 15), ("shrink09", avr <= 0.9)]:
                m = base & a13_only & u["is_species1"].to_numpy() & (ds >= 3) & (ds <= 18) & (abn > 0) & (abn <= abn_hi) & (opr >= op_lo) & (opr <= op_hi) & f_m
                rows.extend(eval_mask("Family_C", f"C_abn{int(abn_hi)}_ds3_18_op{int(op_lo*100)}_{int(op_hi*100)}_{f_nm}", m))
    for cy in (2, 3):
        for f_nm, f_m in [("noLasa_miss0", (lasa < 15) & (miss == 0)), ("shrink075_noLasa", (avr <= 0.75) & (lasa < 15)), ("mkt>=1.3T", mkt_t >= 1.3)]:
            for op_lo, op_hi in [(-0.04, 0.01), (0.01, 0.05)]:
                m = sp1 & (ds >= 2) & (ds <= 6) & (cyin >= cy) & (t1r < 0) & (opr >= op_lo) & (opr <= op_hi) & f_m
                rows.extend(eval_mask("Family_C", f"C_yin{cy}_op{int(op_lo*100)}_{int(op_hi*100)}_{f_nm}", m))

    # Grid D: Big-amt popular core
    for a_min in (20.0, 30.0):
        for op_lo, op_hi in [(-0.04, -0.005), (-0.03, 0.01), (0.01, 0.04)]:
            for f_nm, f_m in [("adv<35", adv < 35), ("adv>=35_shrink", (adv >= 35) & (avr <= 0.85)), ("zt20>=2_miss0", (zt20 >= 2) & (miss == 0)), ("inst>0.3_noLasa", (u["t1_lhb_inst_net_yi"].fillna(0) >= 0.3).to_numpy() & (lasa < 15)), ("north>0.3_shrink", (u["t1_lhb_north_net_yi"].fillna(0) >= 0.3).to_numpy() & (avr <= 0.9)), ("mkt>=1.3T_shrink", (mkt_t >= 1.3) & (avr <= 0.85))]:
                m = sp2 & (amt >= a_min) & (dm20 > 0) & (dm5 >= -0.04) & (dm5 <= 0.03) & (t1r < 0) & (opr >= op_lo) & (opr <= op_hi) & f_m
                rows.extend(eval_mask("Family_D", f"D_amt{int(a_min)}_op{int(op_lo*100)}_{int(op_hi*100)}_{f_nm}", m))

    # Grid E: LHB / ZYDL / Youzi / Quant / Inst
    zyd_n = u["t1_zydl_net_w"].fillna(0).to_numpy()
    zyd_b = u["t1_zydl_buy_w"].fillna(0).to_numpy()
    fyz_n = u["t1_fyz_net_w"].fillna(0).to_numpy()
    re_cnt = u["t1_yz_reentry_cnt"].fillna(0).to_numpy()
    for nm, m in [
        ("E_zyd_net>0_op_m2_p2", base.to_numpy() & a14.to_numpy() & (zyd_n > 0) & (opr >= -0.02) & (opr <= 0.02)),
        ("E_zyd_buy1000_drop_op_m5_p4", base.to_numpy() & a14.to_numpy() & (zyd_b >= 1000) & (t1r <= -0.02) & (opr >= -0.05) & (opr <= 0.04)),
        ("E_fyz_net>3000_noLasa_op_m2_p2", base.to_numpy() & a14.to_numpy() & (fyz_n >= 3000) & (lasa < 12) & (opr >= -0.02) & (opr <= 0.02)),
        ("E_fyz_reentry_noLasa_drop", base.to_numpy() & a14.to_numpy() & (re_cnt >= 1) & (lasa < 12) & (t1r < 0) & (opr >= -0.04) & (opr <= 0.02)),
        ("E_youzi>0.3_noLasa_ds1_5_op_m2_p2", sp1 & (ds >= 1) & (ds <= 5) & (u["t1_lhb_youzi_net_yi"].fillna(0).to_numpy() >= 0.3) & (lasa < 10) & (opr >= -0.02) & (opr <= 0.02)),
        ("E_inst>0.5_20cm_ds1_5", sp1 & is20 & (ds >= 1) & (ds <= 5) & (u["t1_lhb_inst_net_yi"].fillna(0).to_numpy() >= 0.5) & (opr >= -0.05) & (opr <= 0.03)),
    ]:
        rows.extend(eval_mask("Family_E", nm, m))

    # Grid F: ZSXQ & TGB
    d25 = (d >= "2025-02-13")
    zz60 = u["t1_zsxq_z60"].fillna(-9).to_numpy()
    zpre = u["t0_zsxq_preopen_cnt"].fillna(0).to_numpy()
    zrisk = u["t1_zsxq_risk_5d"].fillna(0).to_numpy()
    t_core = u["tgb_conv_core_cnt"].fillna(0).to_numpy()
    t_bull = u["tgb_pure_bull_cnt"].fillna(0).to_numpy()
    t_bear = u["tgb_bear_cnt"].fillna(0).to_numpy()
    t_ment = u["tgb_mention_cnt"].fillna(0).to_numpy()
    for nm, m in [
        ("F_zsxq_pre>=2_z>=1.5_noLasa_op_m3_0", base.to_numpy() & a14.to_numpy() & d25 & (zrisk == 0) & (zpre >= 2) & (zz60 >= 1.5) & (lasa < 15) & (t1r < 0) & (opr >= -0.03) & (opr <= 0.0)),
        ("F_zsxq_pre>=3_ds1_5_op_m4_p1", base.to_numpy() & a14.to_numpy() & d25 & (zrisk == 0) & (zpre >= 3) & (ds >= 1) & (ds <= 5) & (opr >= -0.04) & (opr <= 0.01)),
        ("F_tgb_core>=1_bull>=1_noBear_op_m3_p2", base.to_numpy() & a14.to_numpy() & d25 & (t_core >= 1) & (t_bull >= 1) & (t_bear == 0) & (opr >= -0.03) & (opr <= 0.02)),
        ("F_tgb_ment>=2_noBear_ds1_8_op_m3_p1", base.to_numpy() & a14.to_numpy() & d25 & (t_ment >= 2) & (t_bear == 0) & (ds >= 1) & (ds <= 8) & (opr >= -0.03) & (opr <= 0.01)),
        ("F_tgb_core>=1_noBear_ds1_10_op_m3_p2", base.to_numpy() & a14.to_numpy() & d25 & (t_core >= 1) & (t_bear == 0) & (ds >= 1) & (ds <= 10) & (opr >= -0.03) & (opr <= 0.02)),
    ]:
        rows.extend(eval_mask("Family_F", nm, m))

    res = pd.DataFrame(rows)
    return res


if __name__ == "__main__":
    t0 = time.time()
    u = pd.read_parquet(CACHE_DIR / "univ_full_pit.parquet")
    res = fast_probe_grid(u)
    res.to_csv(CACHE_DIR / "deep_slice_grid_hits.csv", index=False)
    print(f"Grid finished in {time.time()-t0:.1f}s | {len(res)} positive hits")
    if not res.empty:
        print("=== 5Y PERMANENT HITS ===")
        p = res[res["perm"]].sort_values(["d3%", "d2%"], ascending=False)
        print(p.head(25).to_string(index=False))
        print("=== 2025-2026 TRANSIENT HITS ===")
        t = res[res["trans2526"] & (~res["perm"])].sort_values(["d3%", "d4%"], ascending=False)
        print(t.head(25).to_string(index=False))
        print("=== 2026 ONLY HITS ===")
        t26 = res[res["trans26"] & (~res["perm"]) & (~res["trans2526"])].sort_values(["d4%", "d3%"], ascending=False)
        print(t26.head(20).to_string(index=False))
