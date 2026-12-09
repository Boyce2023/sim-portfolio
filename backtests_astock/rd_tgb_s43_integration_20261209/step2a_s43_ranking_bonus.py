#!/opt/homebrew/bin/python3.13
"""step2a_s43_ranking_bonus.py — Exact S4.3 merged single-slot test of TGB off-table ranking/priority bonus."""
import os, pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT = Path(__file__).resolve().parent
ATT_DIR = SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209"
C_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
for p in (SIM / "scripts", C_DIR, YF_DIR, ATT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _yf_data_lib as ydl, step2b_9strat_swap_sim as s2b
import step4_layer3_merged_s42_and_stress as s4, step5_forward_mirror_daybyday_c2 as s5

def load_tgb_maps():
    t = pd.read_parquet(SIM / "backtests_astock/taoguba_kol_backtest_20261209/tgb_core6_longterm_signals_v3.parquet")
    t["c6"] = t["c6"].astype(str).str.zfill(6)
    t["buy_d"] = t["buy_d"].astype(str).str[:10]
    t["pub_s"] = t["pub_dt"].astype(str)
    # Strict PIT: post strictly before buy_d 09:25
    t = t[~((t["pub_s"].str[:10] == t["buy_d"]) & (t["pub_s"].str[11:16] >= "09:25"))].copy()
    ex5 = t[t["kol"] != "偶特慢慢"]
    c4 = t[t["kol"].isin(["风一样的胖刺猬", "翔宇研股", "朱雀路作手", "玫瑰抓龙头"])]
    a = pd.read_parquet(SIM / "backtests_astock/rd_tgb_core6_reverse_engineer_20261209/stage1_core6_complete_audited.parquet")
    a["c6"] = a["c6"].astype(str).str.zfill(6)
    a["buy_d"] = a["buy_d"].astype(str).str[:10]
    a4 = a[a["kol"].isin(["风一样的胖刺猬", "翔宇研股", "朱雀路作手", "玫瑰抓龙头"]) & a["audit_tag"].isin(["STRICT_FWD", "STRICT_FWD_MISSED"])]
    def mk(df):
        return df.groupby(["buy_d", "c6"])["kol"].nunique().to_dict()
    return {"ex5": mk(ex5), "c4": mk(c4), "all6": mk(t), "aud4": mk(a4)}

def attach_tgb(df, mp):
    d = df.copy()
    d["tgb_n"] = [mp.get((str(dt)[:10], str(c).zfill(6)), 0) for dt, c in zip(d["buy_date"], d["code6"])]
    return d

def make_tgb_rank_key(base_fn, mode: str, b1: float = 10.0, b2: float = 20.0):
    def _k(r, dt="", m=None):
        n = int(r.get("tgb_n", 0))
        if mode == "score_only":
            r2 = dict(r)
            r2["score"] = float(r["score"]) + (b2 if n >= 2 else (b1 if n == 1 else 0.0))
            return base_fn(r2, dt, m)
        bk = base_fn(r, dt, m)
        if mode == "cross_hit1":
            return (0 if n >= 1 else 1,) + bk
        if mode == "cross_hit2":
            return (0 if n >= 2 else 1,) + bk
        if mode == "cross_20cm_to_10cm":
            # Only let TGB-backed 20cm compete inside grp=0 (still respects prio/phase or jumps to prio 4.2)
            r2 = dict(r)
            if n >= 1:
                r2["score"] = float(r["score"]) + (b2 if n >= 2 else b1)
            bk2 = base_fn(r2, dt, m)
            if n >= 1 and str(r["sid"]).startswith("s_20cm"):
                return (0.0, 0, 4.2, -float(r2["score"]), int(r["buy_hhmm"]), bk2[-1])
            return bk2
        return bk
    return _k

def run_suite():
    assets = ydl.load_all_assets()
    bundle = pickle.load(open(C_DIR / "_cache/s41_11strat_datasets.pkl", "rb"))
    cal_full = [str(d)[:10] for d in assets["cal_full"]]
    prev_m = {cal_full[i]: cal_full[i - 1] for i in range(1, len(cal_full))}
    d30 = s5.apply_live_c2(s5.attach_live_helper_daybyday(bundle["df30_9"], prev_m), 8.0)
    d80 = s5.apply_live_c2(s5.attach_live_helper_daybyday(bundle["df80_9"], prev_m), 8.0)
    base_fn = s2b.make_custom_rank_key(s4.S42_PRIO, "s4_default", None)
    maps = load_tgb_maps()

    # Check hit counts on multi-cand days first
    d80_25 = attach_tgb(d80[d80["buy_date"] >= "2025-01-01"], maps["ex5"])
    mc_days = d80_25.groupby("buy_date").filter(lambda g: len(g) >= 2 and (g["tgb_n"] > 0).any() and (g["tgb_n"] == 0).any())
    print(f"2025-2026 S4.3 multi-cand days w/ mixed TGB(ex5) & non-TGB: {mc_days['buy_date'].nunique()} days ({len(mc_days)} rows)")

    tests = [
        ("BASE_S43_LIVE", "ex5", None, 0, 0),
        ("EX5_ScoreBonus_+5/+10", "ex5", "score_only", 5, 10),
        ("EX5_ScoreBonus_+10/+20", "ex5", "score_only", 10, 20),
        ("EX5_ScoreBonus_+20/+40", "ex5", "score_only", 20, 40),
        ("EX5_20cmBumpTo10cm_+10", "ex5", "cross_20cm_to_10cm", 10, 20),
        ("EX5_CrossAll_Hit1First", "ex5", "cross_hit1", 0, 0),
        ("EX5_CrossAll_Hit2First", "ex5", "cross_hit2", 0, 0),
        ("C4_ScoreBonus_+10/+20", "c4", "score_only", 10, 20),
        ("C4_CrossAll_Hit1First", "c4", "cross_hit1", 0, 0),
        ("C4_CrossAll_Hit2First", "c4", "cross_hit2", 0, 0),
        ("AUD4_ScoreBonus_+10/+20", "aud4", "score_only", 10, 20),
        ("AUD4_CrossAll_Hit1First", "aud4", "cross_hit1", 0, 0),
    ]
    sims = {}
    print("\n=== EFFECT A: S4.3 同日多票排序加分实测 (2025-01-02..2026-12-03 | 80bps为主) ===")
    for name, mkey, mode, b1, b2 in tests:
        x30, x80 = attach_tgb(d30, maps[mkey]), attach_tgb(d80, maps[mkey])
        fn = base_fn if mode is None else make_tgb_rank_key(base_fn, mode, b1, b2)
        a, b = s2b.run_9strat_slot_sim(assets, x30, x80, fn, lo_dt="2025-01-02", hi_dt="2026-12-03")
        sims[name] = (a, b)
        s25 = s4.summarize_sim(b, b, "2025-01-02", "2025-12-31")
        s26 = s4.summarize_sim(b, b, "2026-01-01", "2026-12-03")
        q3 = s4.summarize_sim(b, b, "2026-07-01", "2026-09-30")
        q4 = s4.summarize_sim(b, b, "2026-10-01", "2026-12-03")
        sf = s4.summarize_sim(b, b, "2025-01-02", "2026-12-03")
        print(f"  {name:26s} | 25({s25['n']:2d}):{s25['x80']:5.2f}x | 26({s26['n']:2d}):{s26['x80']:5.2f}x(ex3={s26['ex3']:4.2f}x mdd={s26['mdd']:4.1f}% wr={s26['wr']:4.1f}%) | Q3:{q3['x80']:4.2f}x Q4:{q4['x80']:4.2f}x | 2Y_80={sf['x80']:7.1f}x ex3={sf['ex3']:5.1f}x cal={sf['cal']:4.1f}")

    bk = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in sims["BASE_S43_LIVE"][1]["tdf"].itertuples(index=False)}
    for tag in ("EX5_ScoreBonus_+10/+20", "EX5_CrossAll_Hit1First", "C4_CrossAll_Hit1First", "AUD4_CrossAll_Hit1First"):
        ck = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in sims[tag][1]["tdf"].itertuples(index=False)}
        dr, ad = sorted(set(bk) - set(ck)), sorted(set(ck) - set(bk))
        print(f"\n--- [{tag} vs BASE] DROP={len(dr)} (avg={np.mean([bk[k][1] for k in dr]) if dr else 0:+.2f}%) | ADD={len(ad)} (avg={np.mean([ck[k][1] for k in ad]) if ad else 0:+.2f}%) ---")
        for k in dr: print(f"  DROP {k[0]} {k[1]:16s} {k[2]}{bk[k][0]} ({bk[k][1]:+.2f}%)")
        for k in ad: print(f"  ADD  {k[0]} {k[1]:16s} {k[2]}{ck[k][0]} ({ck[k][1]:+.2f}%)")

if __name__ == "__main__":
    run_suite()
