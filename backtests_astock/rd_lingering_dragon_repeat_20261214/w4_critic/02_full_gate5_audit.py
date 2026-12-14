#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""02_full_gate5_audit.py — Independent Gate 5 Red-Team Stress & Slot-Luck Audit."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
BASE = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214"
OUT = BASE / "w4_critic"
sys.path.insert(0, str(SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/transient_26h2"))
import _common_26h2 as c26


def sim_slots(df: pd.DataFrame, slots: int, fee: float, sort_asc: bool = False, rand_seed: int | None = None) -> dict:
    empty = {"n": 0, "wr": 0.0, "nav": 1.0, "st1": 1.0, "st3": 1.0, "stStk": 1.0, "top_stk": "", "mdd": 0.0, "avg": 0.0, "med": 0.0, "plr": 0.0}
    sub = df[df["gross_ret"].notna() & np.isfinite(df["gross_ret"])].copy()
    if sub.empty: return empty
    if rand_seed is not None:
        sub["_rk"] = np.random.default_rng(rand_seed).random(len(sub))
        sub = sub.sort_values(["buy_date", "_rk", "code6"], ascending=[True, False, True], kind="mergesort")
    else:
        sub = sub.sort_values(["buy_date", "score", "code6"], ascending=[True, sort_asc, True], kind="mergesort")
    active, picked = [], []
    for r in sub.itertuples(index=False):
        bd, bh = str(r.buy_date)[:10], int(getattr(r, "buy_hhmm", 925))
        active = [a for a in active if (a[0] > bd) or (a[0] == bd and a[1] >= bh)]
        if len(active) < slots and r.code6 not in {a[2] for a in active}:
            picked.append(r)
            active.append((str(r.exit_date)[:10], int(getattr(r, "exit_hhmm", 1500)), r.code6))
    if not picked: return empty
    pdf = pd.DataFrame(picked)
    r_raw = pdf["gross_ret"].to_numpy(float) - fee
    r_slot = r_raw / slots
    sr = np.sort(r_slot)
    pdf["_rs"] = r_slot
    stk_c = pdf.groupby("code6")["_rs"].apply(lambda s: float(np.prod(1.0 + s.to_numpy())))
    top_stk = str(stk_c.idxmax())
    eq = np.cumprod(1.0 + r_slot)
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    w, l = r_raw[r_raw > 0], r_raw[r_raw <= 0]
    plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() < 0 else (99.0 if len(w) else 0.0)
    return {
        "n": int(len(r_raw)), "wr": round(float((r_raw > 0).mean() * 100.0), 1),
        "avg": round(float(r_raw.mean() * 100.0), 2), "med": round(float(np.median(r_raw) * 100.0), 2),
        "plr": round(plr, 2), "nav": round(float(np.prod(1.0 + r_slot)), 4),
        "st1": round(float(np.prod(1.0 + sr[:-1])) if len(sr) > 1 else 1.0, 4),
        "st3": round(float(np.prod(1.0 + sr[:-3])) if len(sr) > 3 else 1.0, 4),
        "stStk": round(float(np.prod(1.0 + pdf.loc[pdf["code6"] != top_stk, "_rs"].to_numpy())), 4),
        "top_stk": top_stk, "mdd_tr": round(float(np.min(eq / pk - 1.0) * 100.0), 2),
    }


def main():
    led = pd.read_parquet(BASE / "w3_integration/final_candidates_ledger.parquet")
    ctx = c26.load_market_context()
    cal, c3_ret = ctx["cal"], ctx["c3_ret"]
    wins = [
        ("Pre924", "2021-11-01", "2024-09-23"), ("924_Burst", "2024-09-24", "2024-11-15"),
        ("P1_21_24", "2021-11-01", "2024-10-31"), ("P2_2025", "2025-01-01", "2025-12-31"),
        ("P3a_26H1", "2026-01-01", "2026-06-30"), ("P4_26H2", "2026-07-01", "2026-12-11"),
        ("P3_2026", "2026-01-01", "2026-12-11"), ("E25_26", "2025-01-01", "2026-12-11"),
        ("ALL_5Y", "2021-11-01", "2026-12-11"),
    ]
    hs = {w: round(float(np.prod([1.0 + c3_ret.get(d, 0.0) for d in cal if a <= d <= b])), 4) for w, a, b in wins}
    print("HS300:", hs)
    specs = [
        ("C1_2slot_ALL", led[led["pattern_id"] == "C1_FamA_20cm_DeepDip_ZT93"], 2),
        ("C1_2slot_GE13T", led[(led["pattern_id"] == "C1_FamA_20cm_DeepDip_ZT93") & (led["t1_mkt_t"] >= 1.3)], 2),
        ("C1_1slot_GE13T", led[(led["pattern_id"] == "C1_FamA_20cm_DeepDip_ZT93") & (led["t1_mkt_t"] >= 1.3)], 1),
        ("C3_Full_1slot", led[led["pattern_id"] == "C3_FamC_AbnCtrl_Wave2_T3C"], 1),
        ("C3_Full_2slot", led[led["pattern_id"] == "C3_FamC_AbnCtrl_Wave2_T3C"], 2),
        ("C3_Full_1slot_GE13T", led[(led["pattern_id"] == "C3_FamC_AbnCtrl_Wave2_T3C") & (led["t1_mkt_t"] >= 1.3)], 1),
        ("C3_A14_1slot", led[(led["pattern_id"] == "C3_FamC_AbnCtrl_Wave2_T3C") & (led["a14_pass"] == True)], 1),
        ("C3_A14_2slot", led[(led["pattern_id"] == "C3_FamC_AbnCtrl_Wave2_T3C") & (led["a14_pass"] == True)], 2),
        ("C4_1slot", led[led["pattern_id"] == "C4_FamE_ZYDL_FlatOpen_T3C"], 1),
        ("C4_2slot", led[led["pattern_id"] == "C4_FamE_ZYDL_FlatOpen_T3C"], 2),
        ("C2b_1slot", led[led["pattern_id"] == "C2b_FamB_All_Plat_VolExp_Gap"], 1),
        ("C5_1slot", led[led["pattern_id"] == "C5_FamF_TGB_CoreBull_NoBear"], 1),
    ]
    out = {}
    for name, df_c, sl in specs:
        print(f"\n--- {name} (slots={sl}, raw_n={len(df_c)}) ---")
        out[name] = {}
        for wn, a, b in wins:
            sub = df_c[(df_c["buy_date"] >= a) & (df_c["buy_date"] <= b)]
            r80, r120, r150, r200 = (sim_slots(sub, sl, f) for f in (0.008, 0.012, 0.015, 0.020))
            out[name][wn] = {"80": r80, "120": r120, "150": r150, "200": r200, "hs300": hs[wn]}
            if wn in ("Pre924", "924_Burst", "P2_2025", "P3a_26H1", "P4_26H2", "P3_2026", "E25_26", "ALL_5Y"):
                print(f"  {wn:9s}: n={r80['n']:3d} wr={r80['wr']:5.1f}% avg={r80['avg']:+6.2f}% med={r80['med']:+6.2f}% plr={r80['plr']:4.2f} | 80={r80['nav']:5.3f} 120={r120['nav']:5.3f} 150={r150['nav']:5.3f} 200={r200['nav']:5.3f} | st1={r80['st1']:5.3f} st3={r80['st3']:5.3f} stStk={r80['stStk']:5.3f}({r80['top_stk']})")
        sub25 = df_c[df_c["buy_date"] >= "2025-01-01"]
        b120 = sim_slots(sub25, sl, 0.012)
        rev = sim_slots(sub25, sl, 0.012, sort_asc=True)
        rands = [sim_slots(sub25, sl, 0.012, rand_seed=s)["nav"] for s in range(200)]
        print(f"  [SlotLuck E25_26@120] Base={b120['nav']:.3f}x Rev={rev['nav']:.3f}x MC200 med={np.median(rands):.3f}x p10={np.percentile(rands,10):.3f}x p90={np.percentile(rands,90):.3f}x >1={(np.array(rands)>1).mean()*100:.1f}%")
        out[name]["slot_luck_E25_26_120"] = {"base": b120["nav"], "rev": rev["nav"], "mc_med": round(float(np.median(rands)), 4), "mc_p10": round(float(np.percentile(rands, 10)), 4), "mc_p90": round(float(np.percentile(rands, 90)), 4), "mc_pct_gt1": round(float((np.array(rands) > 1).mean() * 100.0), 1)}
    (OUT / "_stress_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
