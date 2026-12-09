#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step5_forward_mirror_daybyday_c2.py — Strict Day-by-Day Forward-Mirror verification calling live astock_attention_pit_helper (2025-01-02..2026-12-03)."""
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
C_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
for p in (SIM / "scripts", C_DIR, YF_DIR, OUT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import astock_attention_pit_helper as ah  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
import step4_layer3_merged_s42_and_stress as s4  # noqa: E402


def attach_live_helper_daybyday(df_in: pd.DataFrame, prev_m: dict[str, str]) -> pd.DataFrame:
    """Strictly Day-by-Day call the ACTUAL live production helper functions for every 2025-01-02+ candidate."""
    d = df_in.copy()
    d["buy_date"] = d["buy_date"].astype(str).str[:10]
    d["code6"] = d["code6"].astype(str).str.zfill(6)
    d["sig_date"] = d["buy_date"].map(prev_m)
    d["sv_org_60d"] = 0
    d["fund_same_chg"] = 0.0
    d["hn_chg_pct"] = 0.0
    d["brok_orgs90"] = 0.0

    sub25 = d[d["buy_date"] >= "2025-01-01"]
    # Group by sig_date day-by-day and call exact production functions (fail-closed, zero cache shortcut)
    for sd, g in sub25[sub25["sid"] == "s_2to3"].groupby("sig_date", sort=True):
        mp = ah.load_2to3_survey_org60(str(sd), g["code6"].tolist())
        for idx in g.index:
            d.at[idx, "sv_org_60d"] = int(mp.get(d.at[idx, "code6"], 0))
    for sd, g in sub25[sub25["sid"] == "s_20cm_l2_inst"].groupby("sig_date", sort=True):
        mp = ah.load_l2_attention_pit(str(sd), g["code6"].tolist())
        for idx in g.index:
            rec = mp.get(d.at[idx, "code6"], {})
            d.at[idx, "fund_same_chg"] = float(rec.get("fund_same_chg", 0.0))
            d.at[idx, "hn_chg_pct"] = float(rec.get("hn_chg_pct", 0.0))
            d.at[idx, "brok_orgs90"] = float(rec.get("brok_orgs90", 0.0))
    return d


def apply_live_c2(df: pd.DataFrame, f_thr: float = 8.0, sv_thr: int = 20, hn_thr: float = 10.0, pen: float = 5.0) -> pd.DataFrame:
    """Exact mirror of live fast_2to3_today.py + fast_20cm_ranglu_today.py C2 rules."""
    d = df.copy()
    sc = d["score"].astype(float).to_numpy(copy=True)
    st = d["sid"].astype(str).to_numpy()
    m_23_veto = (st == "s_2to3") & (d["sv_org_60d"].to_numpy() >= sv_thr)
    m_l2_veto = (st == "s_20cm_l2_inst") & (d["fund_same_chg"].to_numpy() >= f_thr)
    m_l2_yield = (st == "s_20cm_l2_inst") & ((d["hn_chg_pct"].to_numpy() >= hn_thr) | (d["brok_orgs90"].to_numpy() >= 2))
    # Clamped at 70.01 (matches fast_20cm_ranglu_today.py exact live code!)
    sc[m_l2_yield] = np.maximum(70.01, sc[m_l2_yield] - pen)
    d["score"] = sc
    return d[(~m_23_veto) & (~m_l2_veto)].reset_index(drop=True)


def main() -> None:
    t0 = time.time()
    assets = ydl.load_all_assets()
    bundle = pickle.load(open(C_DIR / "_cache/s41_11strat_datasets.pkl", "rb"))
    cal_full = [str(d)[:10] for d in assets["cal_full"]]
    prev_m = {cal_full[i]: cal_full[i - 1] for i in range(1, len(cal_full))}

    # Call ACTUAL LIVE production helper day-by-day across every 2025-2026 signal day!
    df30 = attach_live_helper_daybyday(bundle["df30_9"], prev_m)
    df80 = attach_live_helper_daybyday(bundle["df80_9"], prev_m)
    rank_fn = s2b.make_custom_rank_key(s4.S42_PRIO, "s4_default", None)

    print(f"=== 前视镜 Day-by-Day 实盘函数逐日回放 (2025-01-02..2026-12-03, loaded in {time.time()-t0:.1f}s) ===")
    r_m0_30, r_m0_80 = s2b.run_9strat_slot_sim(assets, df30, df80, rank_fn, lo_dt="2025-01-02", hi_dt="2026-12-03")
    r_f8_30, r_f8_80 = s2b.run_9strat_slot_sim(assets, apply_live_c2(df30, 8.0), apply_live_c2(df80, 8.0), rank_fn, lo_dt="2025-01-02", hi_dt="2026-12-03")
    r_f5_30, r_f5_80 = s2b.run_9strat_slot_sim(assets, apply_live_c2(df30, 5.0), apply_live_c2(df80, 5.0), rank_fn, lo_dt="2025-01-02", hi_dt="2026-12-03")

    for nm, a, b in [("M0_LIVE_BASE", r_m0_30, r_m0_80), ("C2_LIVE_F8(同口径>=8)", r_f8_30, r_f8_80), ("C2_LIVE_F5(同口径>=5)", r_f5_30, r_f5_80)]:
        s25 = s4.summarize_sim(a, b, "2025-01-02", "2025-12-31")
        s26 = s4.summarize_sim(a, b, "2026-01-01", "2026-12-03")
        sf = s4.summarize_sim(a, b, "2025-01-02", "2026-12-03")
        print(f"  {nm:22s} | 2025({s25['n']:2d}): {s25['x30']:6.2f}x/{s25['x80']:6.2f}x wr={s25['wr']:4.1f}% mdd={s25['mdd']:5.1f}% | "
              f"2026({s26['n']:2d}): {s26['x30']:6.2f}x/{s26['x80']:6.2f}x ex3={s26['ex3']:6.2f}x wr={s26['wr']:4.1f}% mdd={s26['mdd']:5.1f}% | "
              f"2Y_80={sf['x80']:8.1f}x ex3={sf['ex3']:6.1f}x cal={sf['cal']:5.1f}")

    # Step-2 Refit Plateau Check across (pen=3/5/8, hn=5/10/15) on 2025+2026 combined
    print("\n=== Step-2 2025+2026 联合高原定标检验 (rank_pen & hn_surge) ===")
    for pen in (3.0, 5.0, 8.0):
        for hn in (5.0, 10.0, 15.0):
            a, b = s2b.run_9strat_slot_sim(assets, apply_live_c2(df30, 8.0, 20, hn, pen), apply_live_c2(df80, 8.0, 20, hn, pen), rank_fn, lo_dt="2025-01-02", hi_dt="2026-12-03")
            s25 = s4.summarize_sim(a, b, "2025-01-02", "2025-12-31")
            s26 = s4.summarize_sim(a, b, "2026-01-01", "2026-12-03")
            sf = s4.summarize_sim(a, b, "2025-01-02", "2026-12-03")
            print(f"  pen={pen:3.0f} hn>={hn:2.0f}% | 25_80={s25['x80']:6.2f}x | 26_80={s26['x80']:6.2f}x(ex3={s26['ex3']:6.2f}x) | 2Y_80={sf['x80']:8.1f}x")

    # Monthly day-by-day equity curve (80bps)
    cal = r_m0_80["cal"]
    df_d = pd.DataFrame({"dt": cal, "ym": [d[:7] for d in cal], "m0": r_m0_80["dr"], "f8": r_f8_80["dr"], "f5": r_f5_80["dr"], "c3": r_m0_80["c300"]})
    m_rows = []
    print("\n=== 逐月收益对比 (80bps, 2025-01 至 2026-12, 核查 4/9/10 月零季节错杀) ===")
    for ym, g in df_d.groupby("ym", sort=True):
        r0 = (np.prod(1.0 + g["m0"]) - 1.0) * 100
        r8 = (np.prod(1.0 + g["f8"]) - 1.0) * 100
        r5 = (np.prod(1.0 + g["f5"]) - 1.0) * 100
        rc = (np.prod(1.0 + g["c3"]) - 1.0) * 100
        m_rows.append({"ym": ym, "m0_pct": round(r0, 2), "f8_pct": round(r8, 2), "f5_pct": round(r5, 2), "diff_f8": round(r8 - r0, 2), "c3_pct": round(rc, 2)})
        mark = " *" if abs(r8 - r0) > 0.05 or abs(r5 - r0) > 0.05 else ""
        print(f"  {ym} | M0={r0:+7.2f}% | C2_F8={r8:+7.2f}% ({r8-r0:+6.2f}pp) | C2_F5={r5:+7.2f}% ({r5-r0:+6.2f}pp) | C300={rc:+6.2f}%{mark}")
    pd.DataFrame(m_rows).to_csv(OUT_DIR / "step5_forward_mirror_monthly.csv", index=False)

    # Exact trade diffs for C2_LIVE_F8 and C2_LIVE_F5
    bk = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in r_m0_30["tdf"].itertuples(index=False)}
    d_rows = []
    for tag, res in [("C2_LIVE_F8", r_f8_30), ("C2_LIVE_F5", r_f5_30)]:
        ck = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in res["tdf"].itertuples(index=False)}
        dr = sorted(set(bk) - set(ck)); ad = sorted(set(ck) - set(bk))
        print(f"\n=== [{tag}] 全 2 年逐笔换票明细: DROP={len(dr)} (均={np.mean([bk[k][1] for k in dr]) if dr else 0:+.2f}%), ADD={len(ad)} (均={np.mean([ck[k][1] for k in ad]) if ad else 0:+.2f}%) ===")
        for k in dr:
            d_rows.append({"tag": tag, "act": "DROP", "dt": k[0], "sid": k[1], "c6": k[2], "name": bk[k][0], "ret": bk[k][1]})
            print(f"  DROP {k[0]} {k[1]:14s} {k[2]}{bk[k][0]} ({bk[k][1]:+.2f}%)")
        for k in ad:
            d_rows.append({"tag": tag, "act": "ADD", "dt": k[0], "sid": k[1], "c6": k[2], "name": ck[k][0], "ret": ck[k][1]})
            print(f"  ADD  {k[0]} {k[1]:14s} {k[2]}{ck[k][0]} ({ck[k][1]:+.2f}%)")
    pd.DataFrame(d_rows).to_csv(OUT_DIR / "step5_forward_mirror_diffs.csv", index=False)
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
