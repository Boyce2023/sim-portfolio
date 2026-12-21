#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_portfolio_ablation.py — Exact S6.2 5Y ablation of s_20cm_l1_lowopen (1-slot, 2-slot, DEW, D15)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
for p in (SIM / "scripts", SIM / "backtests_astock/rd_prior_surge_all_strategies_20261217"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from load_s62_backtest_ssot import load_s62_ssot
import _s62_ssot_lib as lib
import step3_portfolio_ablation as p3

OUT_DIR = SIM / "backtests_astock/rd_20cm_l1_l4_ablation_merge_20261221"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_2slot(pool: pd.DataFrame, cal: list[str], hs300_map: dict[str, float], fee_bps: float = 120.0) -> dict:
    """Strict 2-slot (50%/50% per slot) mechanical rotation, zero lookahead, T+1 non-overlap per slot."""
    d = pool.copy()
    d["buy_date"] = d["buy_date"].astype(str).str[:10]
    d["exit_date"] = d["exit_date"].astype(str).str[:10]
    d = d[~d["is_untrig"].astype(bool)] if "is_untrig" in d.columns else d
    fee_adj = (fee_bps - 80.0) / 10000.0 if "net_ret" in d.columns else 0.0
    by_dt = {dt: g.sort_values(["prio", "score", "tie_amt_bps"], ascending=[True, False, False]) for dt, g in d.groupby("buy_date")}
    slots: list[dict | None] = [None, None]
    nav, peak, mdd, trades = 1.0, 1.0, 0.0, []
    cal_idx = {dt: i for i, dt in enumerate(cal)}
    daily_nav = {}
    for dt in cal:
        # release slots whose exit_date <= dt
        day_pnl = 0.0
        for s_i in range(2):
            if slots[s_i] is not None and slots[s_i]["exit_date"] <= dt:
                day_pnl += 0.5 * slots[s_i]["ret"]
                slots[s_i] = None
        if day_pnl != 0.0:
            nav *= (1.0 + day_pnl)
            peak = max(peak, nav)
            mdd = min(mdd, nav / peak - 1.0)
        # fill free slots (at most 1 buy per day per unique code, up to free slot count)
        if dt in by_dt:
            held_codes = {s["code6"] for s in slots if s is not None}
            for r in by_dt[dt].itertuples(index=False):
                free = [i for i in range(2) if slots[i] is None]
                if not free:
                    break
                c6 = str(r.code6).zfill(6)
                if c6 in held_codes:
                    continue
                ret = float(r.net_ret) - fee_adj
                ex_dt = str(r.exit_date)[:10]
                if ex_dt not in cal_idx:
                    ex_dt = dt
                slots[free[0]] = {"code6": c6, "exit_date": ex_dt, "ret": ret}
                held_codes.add(c6)
                trades.append({"buy_date": dt, "exit_date": ex_dt, "code6": c6, "strategy": str(r.strategy), "ret": ret})
        daily_nav[dt] = nav
    # flush remaining
    for s in slots:
        if s is not None:
            nav *= (1.0 + 0.5 * s["ret"])
            peak = max(peak, nav)
            mdd = min(mdd, nav / peak - 1.0)
    return {"nav": nav, "mdd%": round(mdd * 100, 2), "trades": pd.DataFrame(trades), "daily_nav": daily_nav}


def summarize_trades(tdf: pd.DataFrame, lo: str, hi: str, rcol: str = "net_ret") -> dict:
    sub = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)]
    if sub.empty:
        return {"n": 0, "wr%": 0.0, "avg%": 0.0, "pl_ratio": 0.0}
    rv = sub[rcol].to_numpy(float)
    wins, loss = rv[rv > 0], rv[rv <= 0]
    plr = float(wins.mean() / abs(loss.mean())) if len(wins) and len(loss) and abs(loss.mean()) > 1e-9 else 0.0
    return {"n": len(rv), "wr%": round(float((rv > 0).mean() * 100), 1), "avg%": round(float(rv.mean() * 100), 2), "pl_ratio": round(plr, 2)}


def main() -> None:
    ssot = load_s62_ssot(verify_sha=True)
    v2, v3 = ssot["v2_s62"].copy(), ssot["v3_s62"].copy()
    t2_m2, t2_m3 = ssot["t2_m2_s62"].copy(), ssot["t2_m3_s62"].copy()
    cal_m2, cal_m3 = [str(x) for x in ssot["cal_m2"]], [str(x) for x in ssot["cal_m3"]]
    prev_all, mkt_amt_t = ssot["prev_all"], ssot["mkt_amt_t"]
    w3 = pickle.load(open(SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w3_hard_gates_20cm/_cache_w3_20cm_gates.pkl", "rb"))
    hs300_map = w3["hs300_map"]
    zdjk_fn = p3.pa.make_strict_zdjk_checker(p3.pa.load_zdjk_records())
    rk_m2 = lib.make_s62_rank_fn(use_cprot=False)
    rk_m3 = lib.make_s62_rank_fn(use_cprot=True)
    all_codes = set(v2["code6"].astype(str).str.zfill(6)) | set(v3["code6"].astype(str).str.zfill(6)) | set(t2_m3["code6"].astype(str).str.zfill(6))
    for lj in pd.concat([v2["legs_json"], v3["legs_json"]]).dropna():
        for lg in json.loads(lj):
            all_codes.add(str(lg["code6"]).zfill(6))
    stk_map = p3.load_universal_stk_map(all_codes, min_date="2021-01-01")
    hi_dt = cal_m3[-1]
    wins = [("5Y", "2021-11-16", hi_dt), ("3Y", "2024-01-01", hi_dt), ("1Y_26", "2026-01-01", hi_dt), ("M2_IS", "2021-11-16", "2024-12-31"), ("M3_OOS", "2025-02-13", hi_dt)]

    variants = {
        "S62_BASE": (v2, v3),
        "DROP_L1": (v2[v2["strategy"] != "20cm_l1_lowopen"].copy(), v3[v3["strategy"] != "20cm_l1_lowopen"].copy()),
    }
    res_store = {}
    for name, (pv2, pv3) in variants.items():
        r2 = p3.run_s6_forward_mirror(pv2, t2_m2, stk_map, rk_m2, cal_m2, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=None, apply_u1_zdjk=False, mkt_amt_map=mkt_amt_t)
        r3 = p3.run_s6_forward_mirror(pv3, t2_m3, stk_map, rk_m3, cal_m3, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
        res_store[name] = (r2, r3, pv2, pv3)

    # Luck-strip DROP_L1 vs BASE
    b_r2, b_r3, b_v2, b_v3 = res_store["S62_BASE"]
    d_r2, d_r3, d_v2, d_v3 = res_store["DROP_L1"]
    lk2 = p3.strip_luck_vs_ref(b_v2, b_r2["tdf"], d_v2, t2_m2, d_r2, stk_map, rk_m2, cal_m2, prev_all, hs300_map, 120.0, "plan_A", ref_t2_df=t2_m2)
    lk3 = p3.strip_luck_vs_ref(b_v3, b_r3["tdf"], d_v3, t2_m3, d_r3, stk_map, rk_m3, cal_m3, prev_all, hs300_map, 120.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t, ref_t2_df=t2_m3)

    print("=== [1] 1-SLOT (OFFICIAL S6.2 120bps) BASE vs DROP_L1 ===")
    for name, (r2, r3, pv2, pv3) in res_store.items():
        cal5 = np.concatenate([r2["cal"], r3["cal"]])
        dr5 = np.concatenate([r2["dr"], r3["dr"]])
        c3_5 = np.concatenate([r2["c300"], r3["c300"]])
        tdf5 = pd.concat([r2["tdf"], r3["tdf"]], ignore_index=True)
        for wn, lo, hi in wins:
            pf = p3._compute_perf(cal5, dr5, c3_5, lo, hi)
            st = summarize_trades(tdf5, lo, hi)
            dew = p3._dew_stats(pv2, pv3, t2_m3, lo, hi, 120.0)
            print(f"  {name:8s} {wn:6s} | n={st['n']:3d} wr={st['wr%']:5.1f}% avg={st['avg%']:+5.2f}% plr={st['pl_ratio']:4.2f} | nav={pf['nav']:13.2f}x mdd={pf['mdd%']:6.2f}% calmar={pf['calmar']:7.1f} ex300={pf['ex300_pp']:+13.1f}pp | DEW_n={dew.get('dew_days',0)} wr={dew.get('dew_wr%',0):.1f}% avg={dew.get('dew_avg%',0):+.2f}%")

    print("\n=== [2] LUCK-STRIP (DROP_L1 vs S62_BASE) ===")
    for wn, lk, lo, hi in [("M2_IS", lk2, "2021-11-16", "2024-12-31"), ("M3_OOS", lk3, "2025-02-13", hi_dt)]:
        pb = p3._compute_perf((b_r2 if wn == "M2_IS" else b_r3)["cal"], (b_r2 if wn == "M2_IS" else b_r3)["dr"], (b_r2 if wn == "M2_IS" else b_r3)["c300"], lo, hi)
        pc = p3._compute_perf(lk["res_casc"]["cal"], lk["res_casc"]["dr"], lk["res_casc"]["c300"], lo, hi)
        print(f"  {wn:6s} | base_nav={pb['nav']:.2f}x -> drop_casc_nav={pc['nav']:.2f}x ({(pc['nav']/pb['nav']-1)*100:+.2f}%) | mdd {pb['mdd%']:.2f}%->{pc['mdd%']:.2f}%")

    print("\n=== [3] EXACT TRADE DIFFS (1-SLOT 120bps) ===")
    for wn, rt_b, rt_d in [("M2_IS", b_r2["tdf"], d_r2["tdf"]), ("M3_OOS", b_r3["tdf"], d_r3["tdf"])]:
        kb = {(str(r.buy_date)[:10], str(r.code6), str(r.sid)): r for r in rt_b.itertuples(index=False)}
        kd = {(str(r.buy_date)[:10], str(r.code6), str(r.sid)): r for r in rt_d.itertuples(index=False)}
        for k in sorted(set(kb) - set(kd)):
            r = kb[k]
            print(f"  [{wn}] DROPPED: {k[0]} {k[1]} {r.name} ({k[2]}) ret120={float(r.net_ret)*100:+.2f}%")
        for k in sorted(set(kd) - set(kb)):
            r = kd[k]
            print(f"  [{wn}] ADDED  : {k[0]} {k[1]} {r.name} ({k[2]}) ret120={float(r.net_ret)*100:+.2f}%")

    print("\n=== [4] 2-SLOT (50%/50% ROTATION 120bps) BASE vs DROP_L1 ===")
    cal_all = sorted(set(cal_m2 + cal_m3))
    for name, (pv2, pv3) in variants.items():
        p_all = pd.concat([pv2, pv3], ignore_index=True)
        r2s = run_2slot(p_all, cal_all, hs300_map, 120.0)
        tdf2 = r2s["trades"]
        for wn, lo, hi in [("5Y", "2021-11-16", hi_dt), ("3Y", "2024-01-01", hi_dt), ("1Y_26", "2026-01-01", hi_dt)]:
            st = summarize_trades(tdf2, lo, hi, "ret")
            dts = [x for x in cal_all if lo <= x <= hi]
            n0 = r2s["daily_nav"].get(dts[0], 1.0)
            n1 = r2s["daily_nav"].get(dts[-1], 1.0)
            c0, c1 = hs300_map.get(dts[0], 1.0), hs300_map.get(dts[-1], 1.0)
            w_nav = n1 / max(n0, 1e-9)
            ex300 = (w_nav - c1 / max(c0, 1e-9)) * 100
            l1_cnt = int((tdf2[(tdf2["buy_date"] >= lo) & (tdf2["buy_date"] <= hi)]["strategy"] == "20cm_l1_lowopen").sum())
            print(f"  2SLOT {name:8s} {wn:6s} | n={st['n']:3d}(L1={l1_cnt:2d}) wr={st['wr%']:5.1f}% avg={st['avg%']:+5.2f}% plr={st['pl_ratio']:4.2f} | nav={w_nav:10.2f}x ex300={ex300:+10.1f}pp")


if __name__ == "__main__":
    import pickle
    main()
