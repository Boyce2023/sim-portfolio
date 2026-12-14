#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""03_run_pit_spotcheck.py — Row-by-row raw PIT spotcheck + monthly breakdown."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
BASE = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214"
OUT = BASE / "w4_critic"
sys.path.insert(0, str(OUT))
sys.path.insert(0, str(SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/transient_26h2"))
import _common_26h2 as c26
import _pit_check_core as pc


def select_spotcheck_rows(led: pd.DataFrame) -> pd.DataFrame:
    picks = []
    for pid in ["C1_FamA_20cm_DeepDip_ZT93", "C3_FamC_AbnCtrl_Wave2_T3C", "C4_FamE_ZYDL_FlatOpen_T3C", "C2b_FamB_All_Plat_VolExp_Gap", "C5_FamF_TGB_CoreBull_NoBear"]:
        sub = led[led["pattern_id"] == pid].dropna(subset=["gross_ret"]).copy()
        top5 = sub.nlargest(5, "gross_ret").assign(sample_tag="TOP5_WIN")
        bot5 = sub.nsmallest(5, "gross_ret").assign(sample_tag="TOP5_LOSS")
        picks.extend([top5, bot5])
    # Include ALL 48 trades of C3 in 2025-2026!
    c3_25 = led[(led["pattern_id"] == "C3_FamC_AbnCtrl_Wave2_T3C") & (led["buy_date"] >= "2025-01-01")].assign(sample_tag="C3_2526_ALL")
    rnd = led.dropna(subset=["gross_ret"]).sample(20, random_state=20261214).assign(sample_tag="RANDOM_20")
    picks.extend([c3_25, rnd])
    df = pd.concat(picks, ignore_index=True)
    return df.drop_duplicates(["pattern_id", "buy_date", "code6"], keep="first").reset_index(drop=True)


def main():
    led = pd.read_parquet(BASE / "w3_integration/final_candidates_ledger.parquet")
    spot = select_spotcheck_rows(led)
    codes = set(spot["code6"].astype(str).str.zfill(6))
    sfc, lhb, tgb_v = pc.load_raw_tables(codes)
    ctx = c26.load_market_context()
    sp_map, _ = c26.compute_abn_series_for_codes(sfc[sfc["date"] >= "2021-06-01"], ctx["cal"], ctx["idx_maps"])

    stk = {c6: g.reset_index(drop=True) for c6, g in sfc.groupby("code6", sort=False)}
    rows = []
    for r in spot.itertuples(index=False):
        c6, bd, sd, ed = str(r.code6).zfill(6), str(r.buy_date)[:10], str(r.sig_date)[:10], str(r.exit_date)[:10]
        g = stk.get(c6)
        if g is None: continue
        d2i = {d: i for i, d in enumerate(g["date"].tolist())}
        ib, isig, ie = d2i.get(bd), d2i.get(sd), d2i.get(ed)
        if ib is None or isig is None or ie is None: continue
        rb, rs, re = g.iloc[ib], g.iloc[isig], g.iloc[ie]
        zt_b, dt_b = pc.exact_zt_dt_px(float(rb["pre_close"]), str(rb["mkt"]))
        buyable_ok = (float(rb["open"]) < zt_b - 1e-4) and (not bool(rb["is_st"])) and (str(rb["board_type"]) != "30cm") and (isig == ib - 1)
        # Recompute exit return (close if exit_hhmm==1500, open if 925; skip exact intraday dev93 px)
        qf_b = float(rb["qfq_factor"]) or 1.0
        qf_e = float(re["qfq_factor"]) or 1.0
        buy_adj = float(rb["open"]) / qf_b
        ex_hh = int(r.exit_hhmm)
        if ex_hh == 1500:
            ex_raw = float(re["close"])
            ret_diff_bps = abs(((ex_raw / qf_e) / buy_adj - 1.0) - float(r.gross_ret)) * 1e4
            exit_dt_lock = bool(re["is_dt"]) and (ie < len(g) - 1)
        elif ex_hh == 925:
            ex_raw = float(re["open"])
            ret_diff_bps = abs(((ex_raw / qf_e) / buy_adj - 1.0) - float(r.gross_ret)) * 1e4
            _, dt_e = pc.exact_zt_dt_px(float(re["pre_close"]), str(re["mkt"]))
            exit_dt_lock = (float(re["open"]) <= dt_e + 1e-4) and bool(re["is_yizi"]) and bool(re["is_dt"])
        else:
            # Intraday DEV93_Intra (1400): check high >= implied exit px >= open
            imp_raw = buy_adj * (1.0 + float(r.gross_ret)) * qf_e
            ret_diff_bps = 0.0 if (float(re["low"]) - 0.02 <= imp_raw <= float(re["high"]) + 0.02) else 999.0
            exit_dt_lock = False
        hold_slice = g.iloc[ib:ie + 1]
        hold_zdjk = bool(hold_slice["zdjk_active"].fillna(False).any())
        hold_dt_any = bool(hold_slice["is_dt"].fillna(False).any())
        sp10, sp30 = sp_map.get((sd, c6), (np.nan, np.nan))
        recalc_abn = min(sp10, sp30) if (np.isfinite(sp10) and np.isfinite(sp30)) else np.nan
        abn_diff = abs(recalc_abn - float(r.t1_min_abn_space)) if pd.notna(r.t1_min_abn_space) and np.isfinite(recalc_abn) else np.nan
        lhb_type, lhb_net_w, lhb_ok = pc.check_c4_lhb(lhb, sd, bd, c6) if "C4" in r.pattern_id else ("", np.nan, True)
        tgb_dt, tgb_n, tgb_ok = pc.check_c5_tgb(tgb_v, bd, c6) if "C5" in r.pattern_id else ("", 0, True)
        rows.append({
            "pattern_id": r.pattern_id, "sample_tag": r.sample_tag, "buy_date": bd, "sig_date": sd, "exit_date": ed,
            "exit_hhmm": ex_hh, "code6": c6, "name": str(rb["name"]), "mkt": str(rb["mkt"]),
            "open_px": round(float(rb["open"]), 2), "zt_px": zt_b, "open_ret%": round(float(rb["open_ret"]) * 100, 2),
            "t1_ret%": round(float(rs["ret"]) * 100, 2), "t1_amt_vs_ma5": round(float(rs["amt_vs_ma5"]), 3) if pd.notna(rs["amt_vs_ma5"]) else np.nan,
            "ledger_gross%": round(float(r.gross_ret) * 100, 2), "ret_diff_bps": round(ret_diff_bps, 2),
            "buyable_ok": buyable_ok, "exit_dt_lock_bug": exit_dt_lock, "hold_zdjk_any": hold_zdjk, "hold_dt_any": hold_dt_any,
            "recalc_sp10": sp10, "recalc_sp30": sp30, "abn_diff": round(abn_diff, 2) if pd.notna(abn_diff) else np.nan,
            "lhb_type": lhb_type, "lhb_net_w": lhb_net_w, "lhb_pit_ok": lhb_ok, "tgb_max_dt": tgb_dt, "tgb_pit_ok": tgb_ok,
        })
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "redteam_pit_spotcheck.csv", index=False)
    print(f"Spotchecked {len(res)} trades -> redteam_pit_spotcheck.csv")
    print("buyable_ok FAIL:", int((~res["buyable_ok"]).sum()), "| exit_dt_lock_bug:", int(res["exit_dt_lock_bug"].sum()),
          "| ret_diff_bps>1:", int((res["ret_diff_bps"] > 1.0).sum()), "| max_ret_diff_bps:", res["ret_diff_bps"].max())
    print("abn_diff>0.1:", int((res["abn_diff"].dropna() > 0.1).sum()), "| max_abn_diff:", res["abn_diff"].dropna().max())
    print("C4 lhb_type counts:", res[res["pattern_id"].str.contains("C4")]["lhb_type"].value_counts().to_dict(),
          "| lhb_pit_ok FAIL:", int((~res["lhb_pit_ok"]).sum()))
    print("C5 tgb_pit_ok FAIL:", int((~res["tgb_pit_ok"]).sum()))
    c3s = res[res["pattern_id"] == "C3_FamC_AbnCtrl_Wave2_T3C"]
    print("C3 25-26 hold_zdjk_any:", int(c3s[c3s["buy_date"] >= "2025-01-01"]["hold_zdjk_any"].sum()),
          "| hold_dt_any:", int(c3s[c3s["buy_date"] >= "2025-01-01"]["hold_dt_any"].sum()),
          "| sp10<=12 vs sp30<=12:", int((c3s[c3s["buy_date"] >= "2025-01-01"]["recalc_sp10"] <= 12).sum()),
          "/", int((c3s[c3s["buy_date"] >= "2025-01-01"]["recalc_sp30"] <= 12).sum()))
    if (res["ret_diff_bps"] > 1.0).any():
        print("Ret diff > 1bp rows:\n", res[res["ret_diff_bps"] > 1.0][["pattern_id","buy_date","exit_date","exit_hhmm","code6","ledger_gross%","ret_diff_bps"]].to_string(index=False))

if __name__ == "__main__":
    main()
