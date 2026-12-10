#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""5Y strict-PIT backtest (2021-2026): Do 'growing legacy (老登) stocks' outperform in A-share Beta rallies?"""
from __future__ import annotations
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
import sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/laodeng_beta_audit_20261210"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(L50_DIR))
import l50_referee as ref, stage4_l50_modules as s4a  # noqa: E402

LAODENG_CORE = {"食品饮料","家用电器","银行","房地产","建筑装饰","建筑材料","煤炭","石油石化","公用事业","交通运输","钢铁","商贸零售","纺织服饰","轻工制造","社会服务","美容护理","农林牧渔","基础化工"}
TECH_CORE = {"电子","通信","计算机","国防军工","机械设备","电力设备","传媒"}

def build_pit_growth_matrices(cal: np.ndarray, codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly PIT (T, N) matrices of latest announced YSTZ (rev YoY%) and SJLTZ (np YoY%)."""
    T, N = len(cal), len(codes)
    c2j = {str(c).zfill(6): i for i, c in enumerate(codes)}
    f = pd.read_parquet(DATA_DIR / "a_fundamentals_pit_2015_2026.parquet",
                        columns=["SECURITY_CODE","REPORTDATE","NOTICE_DATE","YSTZ","SJLTZ"])
    f["c6"] = f["SECURITY_CODE"].astype(str).str.zfill(6)
    f["j"] = f["c6"].map(c2j).fillna(-1).astype(np.int32)
    f = f[f["j"] >= 0].copy()
    f["nd"] = f["NOTICE_DATE"].astype(str).str[:10]
    f["rd"] = f["REPORTDATE"].astype(str).str[:10]
    f = f.sort_values(["j","nd","rd"], kind="mergesort")
    ys_m = np.full((T, N), np.nan, dtype=np.float32)
    sj_m = np.full((T, N), np.nan, dtype=np.float32)
    cal_s = np.asarray(cal, dtype="U10")
    jj = f["j"].to_numpy(np.int32)
    nds = f["nd"].to_numpy("U10")
    ys_v = pd.to_numeric(f["YSTZ"], errors="coerce").to_numpy(np.float32)
    sj_v = pd.to_numeric(f["SJLTZ"], errors="coerce").to_numpy(np.float32)
    ti_arr = np.searchsorted(cal_s, nds, side="left")
    # Group by j and forward-fill across trading days
    splits = np.flatnonzero(np.diff(jj)) + 1
    for s, e in zip(np.concatenate(([0], splits)), np.concatenate((splits, [len(jj)]))):
        jv = int(jj[s])
        ts, yv, sv = ti_arr[s:e], ys_v[s:e], sj_v[s:e]
        for k in range(len(ts)):
            t0 = int(ts[k])
            if t0 >= T:
                continue
            t1 = int(ts[k + 1]) if (k + 1 < len(ts) and ts[k + 1] > t0) else (T if k + 1 == len(ts) else t0)
            if t1 > t0:
                ys_m[t0:t1, jv] = yv[k]
                sj_m[t0:t1, jv] = sv[k]
    return ys_m, sj_m

def build_pit_sw1(cal: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Strictly PIT (T, N) SW1 group code: 1=LAODENG_CORE, 2=TECH_CORE, 3=NONBANK_FIN, 4=NONFERROUS, 5=PHARMA, 0=OTHER."""
    T, N = len(cal), len(codes)
    c2j = {str(c).zfill(6): i for i, c in enumerate(codes)}
    sw = pd.read_parquet(DATA_DIR / "v3_deps/sw_2021_pit_clean.parquet", columns=["code","sw1","start_date","end_date"])
    sw["j"] = sw["code"].astype(str).str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
    sw = sw[sw["j"] >= 0].copy()
    cal_s = np.asarray(cal, dtype="U10")
    grp = np.zeros((T, N), dtype=np.int8)
    for r in sw.itertuples(index=False):
        s1 = str(r.sw1)
        g = 1 if s1 in LAODENG_CORE else (2 if s1 in TECH_CORE else (3 if s1 == "非银金融" else (4 if s1 == "有色金属" else (5 if s1 == "医药生物" else 0))))
        if g == 0: continue
        t0 = int(np.searchsorted(cal_s, str(r.start_date)[:10], side="left"))
        t1 = int(np.searchsorted(cal_s, str(r.end_date)[:10], side="right")) if pd.notna(r.end_date) and str(r.end_date) not in ("None","") else T
        if t0 < T and t1 > t0:
            grp[t0:min(t1, T), int(r.j)] = g
    return grp

def main() -> None:
    t0 = time.time()
    px = ref._get_px("2026-12-09")
    cal, codes = px["dates"], px["codes"]
    T, N = len(cal), len(codes)
    ys_m, sj_m = build_pit_growth_matrices(cal, codes)
    grp_m = build_pit_sw1(cal, codes)
    ac, ao, ht, is_st, amt = px["ac_ff"], px["ao"], px["ht"], px["is_st"], px["amt_yi"]
    c3 = px["c300_c"].astype(np.float64)
    c3_r1 = np.zeros(T); c3_r1[1:] = c3[1:] / np.maximum(c3[:-1], 1e-6) - 1.0
    # Market EW 1d ret & 20d avg amt for liquid mature stocks
    ew_r1 = np.zeros(T)
    for t in range(1, T):
        m = ht[t] & ht[t-1] & (~is_st[t]) & (ac[t] > 0) & (ac[t-1] > 0)
        ew_r1[t] = float(np.mean(ac[t, m] / ac[t-1, m] - 1.0)) if m.any() else 0.0
    amt20 = pd.DataFrame(amt).rolling(20, min_periods=10).mean().to_numpy(np.float32)

    # Beta Ignition Days: CSI300 >= +1.5% OR EW >= +2.0%, at least 5 trading days apart (non-overlapping rally starts)
    raw_beta = np.flatnonzero((cal >= "2021-01-01") & (cal <= "2026-11-10") & ((c3_r1 >= 0.015) | (ew_r1 >= 0.020)))
    beta_days = []
    for ti in raw_beta:
        if not beta_days or (ti - beta_days[-1] >= 5):
            beta_days.append(int(ti))
    print(f"Found {len(beta_days)} non-overlapping Beta ignition days (2021-2026)")

    # Helper to eval group x growth on a set of signal days (buy T+1 open if not limit-up yizi, hold H days)
    lim_vec = np.where(np.array([str(c).zfill(6).startswith(("300","301","688","689")) for c in codes]), 1.195, 1.095)
    def eval_days(day_list: list[int], H: int) -> pd.DataFrame:
        recs = []
        gnames = {1: "传统老登(消费白马周期)", 2: "科技成长主线", 3: "非银金融(券商)", 4: "有色金属", 5: "医药生物"}
        for g_id, g_nm in gnames.items():
            for gr_nm, g_fn in [
                ("高增(营>=15%&利>=20%)", lambda y, s: (y >= 15.0) & (s >= 20.0)),
                ("稳增(利0..20%)", lambda y, s: (y >= 0.0) & (s >= 0.0) & (s < 20.0)),
                ("下滑(利<0%)", lambda y, s: (s < 0.0)),
            ]:
                day_r, day_ex, day_n = [], [], []
                for ti in day_list:
                    if ti + 1 + H >= T: continue
                    # Buyable T+1 open (exclude yizi >= 9.5%/19.5% & ST & illiquid < 1.5亿)
                    op1, pc0, clH = ao[ti+1], ac[ti], ac[ti+1+H]
                    ok = ht[ti] & ht[ti+1] & (~is_st[ti]) & (amt20[ti] >= 1.5) & (op1 > 0) & (pc0 > 0) & (clH > 0) & (op1 < pc0 * lim_vec)
                    m = ok & (grp_m[ti] == g_id) & np.isfinite(ys_m[ti]) & np.isfinite(sj_m[ti]) & g_fn(ys_m[ti], sj_m[ti])
                    if m.sum() < 3: continue
                    r_stk = (clH[m] / op1[m] - 1.0) * 100.0 - 0.30
                    c3_H = (c3[ti+1+H] / c3[ti+1] - 1.0) * 100.0
                    day_r.append(float(np.mean(r_stk)))
                    day_ex.append(float(np.mean(r_stk)) - c3_H)
                    day_n.append(int(m.sum()))
                if day_r:
                    a, e = np.array(day_r), np.array(day_ex)
                    recs.append({"Group": g_nm, "Growth": gr_nm, "nD": len(a), "avgN": round(float(np.mean(day_n)), 1),
                                 f"R{H}d%": round(float(a.mean()), 2), f"Med{H}d%": round(float(np.median(a)), 2),
                                 f"Ex300%": round(float(e.mean()), 2), f"WR%": round(float((a > 0).mean()*100), 1),
                                 f"Beat300%": round(float((e > 0).mean()*100), 1)})
        return pd.DataFrame(recs)

    for label, dlist in [
        ("ALL_2021_2026_H20", beta_days),
        ("2024_2026_H20", [t for t in beta_days if cal[t] >= "2024-01-01"]),
        ("2026_OOS_H20", [t for t in beta_days if cal[t] >= "2026-01-01"]),
    ]:
        print(f"\n=== {label} (n={len(dlist)} Beta Ignition Days, 20d Hold) ===")
        print(eval_days(dlist, 20).to_string(index=False))

    # Test 2: Specific iconic Beta waves (2024-09-24, 2025-04-08, 2025-06-24, 2026-04-08)
    print("\n=== ICONIC BETA RALLIES (Buy Next Open, Hold 20d & 40d) ===")
    for dt_s in ("2024-09-24", "2025-04-08", "2025-06-24", "2026-04-08"):
        ti = int(np.searchsorted(cal, dt_s))
        if ti + 42 >= T: continue
        d20 = eval_days([ti], 20)
        d40 = eval_days([ti], 40)
        mrg = d20[["Group","Growth","avgN","R20d%","Ex300%"]].merge(d40[["Group","Growth","R40d%"]], on=["Group","Growth"])
        print(f"\n--- Rally {cal[ti]} (CSI300 20d={(c3[ti+21]/c3[ti+1]-1)*100:+.1f}%, 40d={(c3[ti+41]/c3[ti+1]-1)*100:+.1f}%) ---")
        print(mrg[mrg["Group"].isin(["传统老登(消费白马周期)","科技成长主线","非银金融(券商)","有色金属"])].to_string(index=False))

    # Test 3: Inside L5.1 passed signals (2021-2026) — does growing老登 beat or trail tech?
    df = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet")
    m2, m3 = s4a.build_m2_seesaw_pit(px, "2026-12-09"), s4a.build_m3_resid_pit(px, "2026-12-09")
    bun = s4a.build_pit_bundle(df, px, "2026-12-02", m2_daily=m2, m3_mat=m3)
    l50 = s4a.apply_spec(df, bun, "L5_CORE_CLEAN")
    br, sc = l50["br"], l50["sc"]
    ti_df, jj_df = df["sig_ti"].to_numpy(np.int32), df["j"].to_numpy(np.int32)
    g_df, ys_df, sj_df = grp_m[ti_df, jj_df], ys_m[ti_df, jj_df], sj_m[ti_df, jj_df]
    gap = df["t1_open_gap_pct"].to_numpy(np.float64)
    ok_l5 = (sc >= 95.0) & (df["buyable_t1o"].fillna(0).to_numpy() == 1) & (df["tox_90d_t1_0925"].fillna(0).to_numpy() == 0) & (df["reg_risk_10d"].fillna(0).to_numpy() == 0) & (gap >= -2.0) & (gap <= 4.5)
    r_br = np.where(br == "POL", df["fwd_l41exit_15d_net30"]*100, np.where(br == "US", df["fwd_l41exit_20d_net30"]*100, df["fwd_l41exit_10d_net30"]*100))
    print("\n=== INSIDE L5.1 SIGNAL POOL (2021-2026) BY GROUP x PIT GROWTH ===")
    for gid, gnm in [(1,"传统老登"), (2,"科技成长"), (3,"非银券商"), (4,"有色金属"), (5,"医药生物")]:
        for grnm, gm in [("高增(营>=15%&利>=20%)", (ys_df>=15)&(sj_df>=20)), ("稳增(利0..20%)", (ys_df>=0)&(sj_df>=0)&(sj_df<20)), ("下滑(利<0%)", sj_df<0)]:
            m = ok_l5 & (g_df == gid) & gm & np.isfinite(r_br)
            m26 = m & (df["date"].astype(str).to_numpy() >= "2026-01-01")
            if m.sum() == 0: continue
            r_all, r_26 = r_br[m], r_br[m26]
            print(f"  {gnm:8s} | {grnm:20s}: ALL n={m.sum():4d} mean={r_all.mean():+6.2f}% med={np.median(r_all):+6.2f}% WR={(r_all>0).mean()*100:5.1f}% | 2026 n={m26.sum():3d} mean={(r_26.mean() if len(r_26) else np.nan):+6.2f}%")
    print(f"\nDone in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
